import logging

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from . import altcorr, fastba, lietorch
from . import projective_ops as pops
from .lietorch import SE3
from .net import VONet
from .patchgraph import PatchGraph
from .utils import *

mp.set_start_method('spawn', True)


autocast = torch.cuda.amp.autocast
Id = SE3.Identity(1, device="cuda")


class DPVO:

    def __init__(self, cfg, network, ht=480, wd=640, viz=False):
        self.cfg = cfg
        self.huber_delta = float(cfg.BA_HUBER_DELTA)
        if not np.isfinite(self.huber_delta) or self.huber_delta < 0.0:
            raise ValueError("BA_HUBER_DELTA must be finite and nonnegative")
        self.relative_depth_beta = float(cfg.BA_RELATIVE_DEPTH_BETA)
        if not np.isfinite(self.relative_depth_beta) or self.relative_depth_beta < 0.0:
            raise ValueError("BA_RELATIVE_DEPTH_BETA must be finite and nonnegative")
        self._bootstrap_updates_complete = False
        self.load_weights(network)
        self.is_initialized = False
        self.enable_timing = False
        torch.set_num_threads(2)

        self.M = self.cfg.PATCHES_PER_FRAME
        self.N = self.cfg.BUFFER_SIZE

        self.ht = ht    # image height
        self.wd = wd    # image width

        DIM = self.DIM
        RES = self.RES

        ### state attributes ###
        self.tlist = []
        self.counter = 0
        self.hard_skip_since_retained = False
        self.hard_skip_recovery_remaining = 0
        self.numerical_events = []
        self._terminating = False

        # keep track of global-BA calls
        self.ran_global_ba = np.zeros(100000, dtype=bool)

        ht = ht // RES
        wd = wd // RES

        # dummy image for visualization
        self.image_ = torch.zeros(self.ht, self.wd, 3, dtype=torch.uint8, device="cpu")

        ### network attributes ###
        if self.cfg.MIXED_PRECISION:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.half}
        else:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.float}

        ### frame memory size ###
        self.pmem = self.mem = 36 # 32 was too small given default settings
        if self.cfg.LOOP_CLOSURE:
            self.last_global_ba = -1000 # keep track of time since last global opt
            self.pmem = self.cfg.MAX_EDGE_AGE # patch memory

        self.imap_ = torch.zeros(self.pmem, self.M, DIM, **kwargs)
        self.gmap_ = torch.zeros(self.pmem, self.M, 128, self.P, self.P, **kwargs)

        self.pg = PatchGraph(self.cfg, self.P, self.DIM, self.pmem, **kwargs)
        self.frame_quality = torch.ones(
            self.N, dtype=torch.float32, device="cuda"
        )
        self.soft_frame_count = 0

        # classic backend
        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.load_long_term_loop_closure()

        self.fmap1_ = torch.zeros(1, self.mem, 128, ht // 1, wd // 1, **kwargs)
        self.fmap2_ = torch.zeros(1, self.mem, 128, ht // 4, wd // 4, **kwargs)

        # feature pyramid
        self.pyramid = (self.fmap1_, self.fmap2_)

        self.viewer = None
        if viz:
            self.start_viewer()

    def load_long_term_loop_closure(self):
        try:
            from .loop_closure.long_term import LongTermLoopClosure
            self.long_term_lc = LongTermLoopClosure(self.cfg, self.pg)
        except ModuleNotFoundError:
            self.cfg.CLASSIC_LOOP_CLOSURE = False

    def load_weights(self, network):
        # load network from checkpoint file
        if isinstance(network, str):
            from collections import OrderedDict
            state_dict = torch.load(network)
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if "update.lmbda" not in k:
                    new_state_dict[k.replace('module.', '')] = v
            
            self.network = VONet()
            self.network.load_state_dict(new_state_dict)

        else:
            self.network = network

        # steal network attributes
        self.DIM = self.network.DIM
        self.RES = self.network.RES
        self.P = self.network.P

        self.network.cuda()
        self.network.eval()

    def start_viewer(self):
        from dpviewer import Viewer

        intrinsics_ = torch.zeros(1, 4, dtype=torch.float32, device="cuda")

        self.viewer = Viewer(
            self.image_,
            self.pg.poses_,
            self.pg.points_,
            self.pg.colors_,
            intrinsics_)

    @property
    def poses(self):
        return self.pg.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.pg.patches_.view(1, self.N*self.M, 3, 3, 3)

    @property
    def intrinsics(self):
        return self.pg.intrinsics_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.pg.index_.view(-1)

    @property
    def imap(self):
        return self.imap_.view(1, self.pmem * self.M, self.DIM)

    @property
    def gmap(self):
        return self.gmap_.view(1, self.pmem * self.M, 128, 3, 3)

    @property
    def n(self):
        return self.pg.n

    @n.setter
    def n(self, val):
        self.pg.n = val

    @property
    def m(self):
        return self.pg.m

    @m.setter
    def m(self, val):
        self.pg.m = val

    def get_pose(self, t):
        # Long stationary prefixes can exceed Python's recursion limit.
        chain = []
        while t not in self.traj:
            t0, dP = self.pg.delta[t]
            chain.append((t, dP))
            t = t0
        pose = SE3(self.traj[t])
        for t, dP in reversed(chain):
            pose = dP * pose
            self.traj[t] = pose.data
        return pose

    def terminate(self):
        self._terminating = True

        if self.is_initialized:
            if self.cfg.CLASSIC_LOOP_CLOSURE:
                self.long_term_lc.terminate(self.n)

            if self.cfg.LOOP_CLOSURE:
                self.append_factors(*self.pg.edges_loop())

            for _ in range(12):
                self.ran_global_ba[self.n] = False
                if self.update() is False:
                    break

        """ interpolate missing poses """
        self.traj = {}
        for i in range(self.n):
            self.traj[self.pg.tstamps_[i]] = self.pg.poses_[i]

        poses = [self.get_pose(t) for t in range(self.counter)]
        poses = lietorch.stack(poses, dim=0)
        poses = poses.inv().data.cpu().numpy()
        tstamps = np.array(self.tlist, dtype=np.float64)
        if self.viewer is not None:
            self.viewer.join()

        # Poses: x y z qx qy qz qw
        return poses, tstamps

    def corr(self, coords, indicies=None, fp32=False):
        """ local correlation volume """
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii1 = ii % (self.M * self.pmem)
        jj1 = jj % (self.mem)
        gmap = self.gmap.float() if fp32 else self.gmap
        pyramid = tuple(fmap.float() for fmap in self.pyramid) if fp32 else self.pyramid
        corr1 = altcorr.corr(gmap, pyramid[0], coords / 1, ii1, jj1, 3)
        corr2 = altcorr.corr(gmap, pyramid[1], coords / 4, ii1, jj1, 3)
        return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)

    def reproject(self, indicies=None):
        """ reproject patch k from i -> j """
        (ii, jj, kk) = indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        coords = pops.transform(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk)
        return coords.permute(0, 1, 4, 2, 3).contiguous()

    def append_factors(self, ii, jj):
        self.pg.jj = torch.cat([self.pg.jj, jj])
        self.pg.kk = torch.cat([self.pg.kk, ii])
        self.pg.ii = torch.cat([self.pg.ii, self.ix[ii]])

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        self.pg.net = torch.cat([self.pg.net, net], dim=1)

    def remove_factors(self, m, store: bool):
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        keep = (~m).nonzero(as_tuple=True)[0]
        if store:
            removed = m.nonzero(as_tuple=True)[0]
            self.pg.ii_inac = torch.cat((self.pg.ii_inac, self.pg.ii.index_select(0, removed)))
            self.pg.jj_inac = torch.cat((self.pg.jj_inac, self.pg.jj.index_select(0, removed)))
            self.pg.kk_inac = torch.cat((self.pg.kk_inac, self.pg.kk.index_select(0, removed)))
            self.pg.weight_inac = torch.cat((self.pg.weight_inac, self.pg.weight.index_select(1, removed)), dim=1)
            self.pg.target_inac = torch.cat((self.pg.target_inac, self.pg.target.index_select(1, removed)), dim=1)
        self.pg.weight = self.pg.weight.index_select(1, keep)
        self.pg.target = self.pg.target.index_select(1, keep)

        self.pg.ii = self.pg.ii.index_select(0, keep)
        self.pg.jj = self.pg.jj.index_select(0, keep)
        self.pg.kk = self.pg.kk.index_select(0, keep)
        self.pg.net = self.pg.net.index_select(1, keep)
        assert self.pg.ii.numel() == self.pg.weight.shape[1]

    def motion_probe(self):
        """ kinda hacky way to ensure enough motion for initialization """
        kk = torch.arange(self.m-self.M, self.m, device="cuda")
        jj = self.n * torch.ones_like(kk)
        ii = self.ix[kk]

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        coords = self.reproject(indicies=(ii, jj, kk))

        with autocast(enabled=self.cfg.MIXED_PRECISION):
            corr = self.corr(coords, indicies=(kk, jj))
            ctx = self.imap[:,kk % (self.M * self.pmem)]
            net, (delta, weight, _) = \
                self.network.update(net, ctx, corr, None, ii, jj, kk)

        return torch.quantile(delta.norm(dim=-1).float(), 0.5)

    def motionmag(self, i, j):
        k = (self.pg.ii == i) & (self.pg.jj == j)
        index = k.nonzero(as_tuple=True)[0]
        ii = self.pg.ii.index_select(0, index)
        jj = self.pg.jj.index_select(0, index)
        kk = self.pg.kk.index_select(0, index)

        flow, _ = pops.flow_mag(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk, beta=0.5)
        return flow.mean().item()

    def keyframe(self):

        i = self.n - self.cfg.KEYFRAME_INDEX - 1
        j = self.n - self.cfg.KEYFRAME_INDEX + 1
        m = self.motionmag(i, j) + self.motionmag(j, i)
 
        if m / 2 < self.cfg.KEYFRAME_THRESH:
            k = self.n - self.cfg.KEYFRAME_INDEX
            t0 = self.pg.tstamps_[k-1]
            t1 = self.pg.tstamps_[k]

            dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k-1]).inv()
            self.pg.delta[t1] = (t0, dP)

            to_remove = (self.pg.ii == k) | (self.pg.jj == k)
            self.remove_factors(to_remove, store=False)

            source_shift = (self.pg.ii > k).to(self.pg.ii.dtype)
            self.pg.kk.add_(source_shift, alpha=-self.M)
            self.pg.ii.sub_(source_shift)
            self.pg.jj.sub_((self.pg.jj > k).to(self.pg.jj.dtype))

            for i in range(k, self.n-1):
                self.pg.tstamps_[i] = self.pg.tstamps_[i+1]
                self.pg.colors_[i] = self.pg.colors_[i+1]
                self.pg.poses_[i] = self.pg.poses_[i+1]
                self.pg.patches_[i] = self.pg.patches_[i+1]
                self.pg.intrinsics_[i] = self.pg.intrinsics_[i+1]

                self.imap_[i % self.pmem] = self.imap_[(i+1) % self.pmem]
                self.gmap_[i % self.pmem] = self.gmap_[(i+1) % self.pmem]
                self.fmap1_[0,i%self.mem] = self.fmap1_[0,(i+1)%self.mem]
                self.fmap2_[0,i%self.mem] = self.fmap2_[0,(i+1)%self.mem]

            self._remove_frame_quality(k)
            self.n -= 1
            self.m-= self.M

            if self.cfg.CLASSIC_LOOP_CLOSURE:
                self.long_term_lc.keyframe(k)

        to_remove = self.ix[self.pg.kk] < self.n - self.cfg.REMOVAL_WINDOW # Remove edges falling outside the optimization window
        if self.cfg.LOOP_CLOSURE:
            # ...unless they are being used for loop closure
            lc_edges = ((self.pg.jj - self.pg.ii) > 30) & (self.pg.jj > (self.n - self.cfg.OPTIMIZATION_WINDOW))
            to_remove = to_remove & ~lc_edges
        self.remove_factors(to_remove, store=True)

    def __run_global_BA(self):
        """ Global bundle adjustment
         Includes both active and inactive edges """
        full_target = torch.cat((self.pg.target_inac, self.pg.target), dim=1)
        full_weight = torch.cat((self.pg.weight_inac, self.pg.weight), dim=1)
        full_ii = torch.cat((self.pg.ii_inac, self.pg.ii))
        full_jj = torch.cat((self.pg.jj_inac, self.pg.jj))
        full_kk = torch.cat((self.pg.kk_inac, self.pg.kk))

        self.pg.normalize()
        lmbda = torch.as_tensor([1e-4], device="cuda")
        t0 = self.pg.ii.min().item()
        fastba.BA(self.poses, self.patches, self.intrinsics,
            full_target, full_weight, lmbda, full_ii, full_jj, full_kk, t0, self.n, M=self.M, iterations=2, eff_impl=True,
            huber_delta=self.huber_delta if self._bootstrap_updates_complete else 0.0,
            relative_depth_beta=self.relative_depth_beta if self._bootstrap_updates_complete else 0.0)
        self.ran_global_ba[self.n] = True

    def update(self):
        if self.pg.ii.numel() == 0:
            return False
        with Timer("other", enabled=self.enable_timing):
            coords = self.reproject()
            if not torch.isfinite(coords).all():
                self._reject_update("projection", "non-finite projected coordinates")
                return False

            with autocast(enabled=True):
                corr = self.corr(coords)
                ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]
                net, (delta, weight, _) = \
                    self.network.update(self.pg.net, ctx, corr, None, self.pg.ii, self.pg.jj, self.pg.kk)

            if not self._finite_network_output(net, delta, weight):
                self._record_numerical_event("network", "retrying non-finite update in float32")
                with autocast(enabled=False):
                    if not torch.isfinite(corr).all():
                        corr = self.corr(coords, fp32=True)
                    net, (delta, weight, _) = self.network.update(
                        self.pg.net.float(), ctx.float(), corr.float(), None,
                        self.pg.ii, self.pg.jj, self.pg.kk,
                    )
                if not self._finite_network_output(net, delta, weight):
                    self._reject_update("network", "float32 update is non-finite")
                    return False

            weight = weight.float()
            weight = self._apply_frame_quality(
                weight, self.pg.ii, self.pg.jj
            )
            target = coords[...,self.P//2,self.P//2] + delta.float()
            if not torch.isfinite(target).all():
                self._reject_update("network", "non-finite target coordinates")
                return False

        self.pg.net = net
        self.pg.target = target
        self.pg.weight = weight

        with Timer("BA", enabled=self.enable_timing):
            accepted = self._bundle_adjust()

            points = pops.point_cloud(SE3(self.poses), self.patches[:, :self.m], self.intrinsics, self.ix[:self.m])
            points = (points[...,1,1,:3] / points[...,1,1,3:]).reshape(-1, 3)
            self.pg.points_[:len(points)] = points[:]
        return accepted

    @staticmethod
    def _finite_network_output(net, delta, weight):
        return bool(torch.stack([
            torch.isfinite(value).all() for value in (net, delta, weight)
        ]).all())

    @staticmethod
    def _valid_poses(poses):
        norms = torch.linalg.vector_norm(poses[..., 3:7], dim=-1)
        return torch.isfinite(poses).all() & torch.isfinite(norms).all() & (norms > 1e-12).all()

    def _record_numerical_event(self, stage, reason, tstamp=None):
        if not hasattr(self, "numerical_events"):
            self.numerical_events = []
        if getattr(self, "_terminating", False):
            stage = "terminate/" + stage
        frame = self.tlist[-1] if tstamp is None else tstamp
        event = {"frame": int(frame), "stage": stage, "reason": reason}
        self.numerical_events.append(event)
        if len(self.numerical_events) <= 20:
            logging.error("DPVO numerical recovery: %s", event)

    def _reject_update(self, stage, reason):
        # Keep edge arrays aligned without storing invalid constraints for global BA.
        self.pg.target = torch.zeros(1, self.pg.ii.numel(), 2, device=self.pg.net.device)
        self.pg.weight = torch.zeros_like(self.pg.target)
        self._record_numerical_event(stage, reason)

    def _bundle_adjust(self):
        global_ba = bool(
            (self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1).any()
        ) and not self.ran_global_ba[self.n]
        old_poses = self.pg.poses_[:self.n].clone()
        old_depths = self.pg.patches_[:self.n, :, 2].clone()
        # normalize() also rescales removed-frame transforms; restore them together.
        old_delta = self.pg.delta.copy() if global_ba else None
        old_points = self.pg.points_[:self.m].clone() if global_ba else None
        old_ran_global_ba = self.ran_global_ba[self.n]
        try:
            if global_ba:
                self.__run_global_BA()
            else:
                t0 = max(self.n - self.cfg.OPTIMIZATION_WINDOW, 1) if self.is_initialized else 1
                lmbda = torch.as_tensor([1e-4], device=self.pg.poses_.device)
                fastba.BA(
                    self.poses, self.patches, self.intrinsics,
                    self.pg.target, self.pg.weight, lmbda,
                    self.pg.ii, self.pg.jj, self.pg.kk, t0, self.n,
                    M=self.M, iterations=2, eff_impl=self.cfg.EFF_IMPL,
                    huber_delta=self.huber_delta if self._bootstrap_updates_complete else 0.0,
                    relative_depth_beta=self.relative_depth_beta if self._bootstrap_updates_complete else 0.0,
                )
            depths = self.pg.patches_[:self.n, :, 2]
            if not (self._valid_poses(self.pg.poses_[:self.n])
                    & torch.isfinite(depths).all() & (depths > 0).all()):
                raise RuntimeError("DPVO numerical: invalid pose or depth after BA")
        except RuntimeError as exc:
            if "DPVO numerical:" not in str(exc) and not isinstance(exc, torch.linalg.LinAlgError):
                raise
            self.pg.poses_[:self.n] = old_poses
            self.pg.patches_[:self.n, :, 2] = old_depths
            if old_delta is not None:
                self.pg.delta = old_delta
                self.pg.points_[:self.m] = old_points
            self.ran_global_ba[self.n] = old_ran_global_ba
            self._record_numerical_event(
                "global-BA" if global_ba else "local-BA", str(exc).splitlines()[0]
            )
            return False
        return True

    def _apply_frame_quality(self, weight, ii, jj):
        """Downweight edges incident to retained soft-quality frames."""
        if self.soft_frame_count == 0:
            return weight

        source_quality = self.frame_quality[ii]
        target_quality = self.frame_quality[jj]
        edge_quality = torch.minimum(source_quality, target_quality)
        edge_quality = edge_quality.to(device=weight.device, dtype=weight.dtype)
        return weight * edge_quality.view(1, -1, 1)

    def _remove_frame_quality(self, k):
        """Keep graph-frame quality aligned after keyframe slot compaction."""
        if self.soft_frame_count == 0:
            return

        removed_was_soft = bool(self.frame_quality[k].item() < 1.0)
        for i in range(k, self.n - 1):
            self.frame_quality[i] = self.frame_quality[i + 1]
        self.frame_quality[self.n - 1] = 1.0
        if removed_was_soft:
            self.soft_frame_count -= 1

    def __edges_forw(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - r), 0)
        t1 = self.M * max((self.n - 1), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(self.n-1, self.n, device="cuda"), indexing='ij')

    def __edges_back(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - 1), 0)
        t1 = self.M * max((self.n - 0), 0)
        return flatmeshgrid(torch.arange(t0, t1, device="cuda"),
            torch.arange(max(self.n-r, 0), self.n, device="cuda"), indexing='ij')

    def _motion_delta(self, tstamp):
        """Predict motion relative to the latest retained graph frame."""
        if self.n < 2 or self.cfg.MOTION_MODEL != 'DAMPED_LINEAR':
            return Id[0]

        i1 = int(self.pg.tstamps_[self.n-1])
        i2 = int(self.pg.tstamps_[self.n-2])
        try:
            dt_prev = float(self.tlist[i1]) - float(self.tlist[i2])
            dt_cur = float(tstamp) - float(self.tlist[i1])
        except (IndexError, TypeError, ValueError):
            return Id[0]

        if (not np.isfinite(dt_prev) or not np.isfinite(dt_cur)
                or dt_prev <= 0.0 or dt_cur < 0.0):
            return Id[0]

        P1 = SE3(self.pg.poses_[self.n-1])
        P2 = SE3(self.pg.poses_[self.n-2])
        xi = self.cfg.MOTION_DAMPING * (dt_cur / dt_prev) * (P1 * P2.inv()).log()
        return self._checked_motion(SE3.exp(xi), tstamp=tstamp)

    def _v1_motion_delta(self):
        """Original DPVO prediction for an ordinary accepted-frame prefix."""
        P1 = SE3(self.pg.poses_[self.n-1])
        P2 = SE3(self.pg.poses_[self.n-2])

        # Preserve the original implementation's timestamp path exactly when
        # no hard-skipped frame needs bridging.
        *_, a, b, c = [1] * 3 + self.tlist
        fac = (c - b) / (b - a)
        xi = self.cfg.MOTION_DAMPING * fac * (P1 * P2.inv()).log()
        return self._checked_motion(SE3.exp(xi))

    def _checked_motion(self, motion, tstamp=None):
        if not self._valid_poses(motion.data):
            self._record_numerical_event(
                "motion", "invalid extrapolation; keeping retained pose", tstamp=tstamp
            )
            return Id[0]
        return motion

    def _accepted_motion_delta(self, tstamp):
        """Use retained timestamps until skipped inputs leave the v1 triplet."""
        if self.hard_skip_recovery_remaining > 0:
            dP = self._motion_delta(tstamp)
            self.hard_skip_recovery_remaining -= 1
        else:
            dP = self._v1_motion_delta()
        self.hard_skip_since_retained = self.hard_skip_recovery_remaining > 0
        return dP

    def skip_frame(self, tstamp):
        """Record a frame without adding it to the optimization graph."""
        if self.n == 0:
            raise RuntimeError("cannot skip a frame before DPVO has retained a pose")

        root = int(self.pg.tstamps_[self.n-1])
        dP = self._motion_delta(tstamp)
        self.tlist.append(tstamp)
        self.pg.delta[self.counter] = (root, dP)
        self.counter += 1
        self.hard_skip_since_retained = True
        self.hard_skip_recovery_remaining = 2

    def __call__(self, tstamp, image, intrinsics, frame_weight=1.0):
        """ track new frame """

        frame_weight = float(frame_weight)
        if not np.isfinite(frame_weight) or not 0.0 < frame_weight <= 1.0:
            raise ValueError(
                "frame_weight must be finite and in (0, 1], "
                f"got {frame_weight!r}"
            )

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc(image, self.n)

        if (self.n+1) >= self.N:
            raise Exception(f'The buffer size is too small. You can increase it using "--opts BUFFER_SIZE={self.N*2}"')

        if self.viewer is not None:
            self.viewer.update_image(image.contiguous())

        image = 2 * (image[None,None] / 255.0) - 0.5
        
        with autocast(enabled=self.cfg.MIXED_PRECISION):
            fmap, gmap, imap, patches, _, clr = \
                self.network.patchify(image,
                    patches_per_image=self.cfg.PATCHES_PER_FRAME, 
                    centroid_sel_strat=self.cfg.CENTROID_SEL_STRAT, 
                    return_color=True)

        ### update state attributes ###
        self.tlist.append(tstamp)
        self.pg.tstamps_[self.n] = self.counter
        self.pg.intrinsics_[self.n] = intrinsics / self.RES

        # color info for visualization
        clr = (clr[0,:,[2,1,0]] + 0.5) * (255.0 / 2)
        self.pg.colors_[self.n] = clr.to(torch.uint8)

        self.pg.index_[self.n + 1] = self.n + 1
        self.pg.index_map_[self.n + 1] = self.m + self.M
        self.frame_quality[self.n] = frame_weight

        if self.n > 1:
            P1 = SE3(self.pg.poses_[self.n-1])
            if self.cfg.MOTION_MODEL == 'DAMPED_LINEAR':
                dP = self._accepted_motion_delta(tstamp)
                self.pg.poses_[self.n] = (dP * P1).data
                if not self._valid_poses(self.pg.poses_[self.n]):
                    self._record_numerical_event("motion", "invalid composition; keeping retained pose")
                    self.pg.poses_[self.n] = P1.data
            else:
                self.pg.poses_[self.n] = self.poses[self.n-1]
                self.hard_skip_since_retained = False
                self.hard_skip_recovery_remaining = 0
        else:
            self.hard_skip_since_retained = False
            self.hard_skip_recovery_remaining = 0

        # TODO better depth initialization
        initial_depth = torch.rand_like(patches[:,:,2,0,0,None,None])
        patches[:,:,2] = torch.where(initial_depth == 0, 1e-4, initial_depth)
        if self.is_initialized:
            s = torch.median(self.pg.patches_[self.n-3:self.n,:,2])
            patches[:,:,2] = s

        self.pg.patches_[self.n] = patches

        ### update network attributes ###
        self.imap_[self.n % self.pmem] = imap.squeeze()
        self.gmap_[self.n % self.pmem] = gmap.squeeze()
        self.fmap1_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 1, 1)
        self.fmap2_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 4, 4)

        self.counter += 1        
        if self.n > 0 and not self.is_initialized:
            if self.motion_probe() < 2.0:
                self.pg.delta[self.counter - 1] = (self.counter - 2, Id[0])
                self.frame_quality[self.n] = 1.0
                return

        self.n += 1
        self.m += self.M
        if frame_weight < 1.0:
            self.soft_frame_count += 1

        if self.cfg.LOOP_CLOSURE:
            if self.n - self.last_global_ba >= self.cfg.GLOBAL_OPT_FREQ:
                """ Add loop closure factors """
                lii, ljj = self.pg.edges_loop()
                if lii.numel() > 0:
                    self.last_global_ba = self.n
                    self.append_factors(lii, ljj)

        # Add forward and backward factors
        self.append_factors(*self.__edges_forw())
        self.append_factors(*self.__edges_back())

        if self.n == 8 and not self.is_initialized:
            self.is_initialized = True

            for itr in range(12):
                self.update()
            self._bootstrap_updates_complete = True

        elif self.is_initialized:
            self.update()
            self.keyframe()

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.attempt_loop_closure(self.n)
            self.long_term_lc.lc_callback()
