"""Model construction: factory coverage, ablation toggles, and head semantics.

Models are built with ``pretrained=False`` so the suite never touches the network
or the ImageNet weight cache.
"""
from __future__ import annotations

import unittest
from contextlib import contextmanager

import torch

from hybridseednet.models.factory import BASELINE_NAMES, MODEL_NAMES, build_model
from hybridseednet.models.hybrid_seed_net_v2 import HybridSeedNetV2
from hybridseednet.models.layers import (
    CBAM,
    ChannelAttention,
    DualHead,
    GatedMultiScaleFusion,
    GlobalContextBranch,
    Mish,
    SpatialAttention,
    TexturePyramid,
)
from hybridseednet.training.ablation import ABLATION_VARIANTS
from hybridseednet.utils.config import apply_overrides, load_config

CONFIG = "configs/default.yaml"
NUM_CLASSES = 4


def no_pretrained(cfg):
    return apply_overrides(cfg, {"model.pretrained": False})


class TestLayers(unittest.TestCase):
    def test_cbam_preserves_shape_and_gradients(self):
        layer = CBAM(8, reduction_ratio=4, spatial_kernel=3)
        x = torch.randn(2, 8, 7, 7, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, x.shape)
        out.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_cbam_output_is_the_input_scaled_by_both_gates_in_order(self):
        """CBAM is channel-refine then spatial-refine, and nothing else.

        Checked structurally rather than by forcing the gates, so the test would
        still catch a stray activation, bias or residual added to the block.
        """
        att = CBAM(4, reduction_ratio=2, spatial_kernel=3).eval()
        x = torch.randn(2, 4, 5, 5)
        with torch.no_grad():
            refined = x * att.channel_att(x)
            expected = refined * att.spatial_att(refined)
            self.assertTrue(torch.allclose(att(x), expected, atol=1e-5))

    def test_cbam_spatial_gate_sees_the_channel_refined_map(self):
        """Applying the gates in the wrong order must give a different result."""
        att = CBAM(4, reduction_ratio=2, spatial_kernel=3).eval()
        x = torch.randn(2, 4, 5, 5)
        with torch.no_grad():
            refined = x * att.channel_att(x)
            correct = refined * att.spatial_att(refined)
            wrong_order = x * att.spatial_att(x) * att.channel_att(x)
            self.assertFalse(torch.allclose(correct, wrong_order, atol=1e-3))

    def test_channel_attention_output_is_a_per_channel_gate(self):
        att = ChannelAttention(8, reduction_ratio=2).eval()
        with torch.no_grad():
            gate = att(torch.randn(3, 8, 4, 4))
        self.assertEqual(gate.shape, (3, 8, 1, 1))
        self.assertTrue(bool(((gate >= 0) & (gate <= 1)).all()))

    def test_spatial_attention_output_is_a_spatial_map(self):
        att = SpatialAttention(kernel_size=3).eval()
        with torch.no_grad():
            gate = att(torch.randn(3, 8, 4, 4))
        self.assertEqual(gate.shape, (3, 1, 4, 4))
        self.assertTrue(bool(((gate >= 0) & (gate <= 1)).all()))

    def test_mish_has_a_known_minimum(self):
        """Mish's minimum is about -0.309, not 0; that is the point of using it."""
        m = Mish()
        x = torch.linspace(-4, 4, 401, requires_grad=True)
        y = m(x)
        self.assertAlmostEqual(float(y.min()), -0.30884, places=3)
        self.assertGreater(float(y.max()), 0.0, "Mish grows without bound above")
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_texture_pyramid_returns_expected_width(self):
        branch = TexturePyramid(64, out_features=32, local_channels=8)
        out = branch(torch.randn(4, 64, 7, 7))
        self.assertEqual(out.shape, (4, 32))

    def test_texture_pyramid_needs_batch_of_two_for_batchnorm(self):
        """BatchNorm1d cannot run on a single sample; make that an explicit error."""
        branch = TexturePyramid(16, out_features=8, local_channels=4)
        with self.assertRaises((RuntimeError, ValueError)):
            branch(torch.randn(1, 16, 7, 7))

    def test_gated_fusion_output_width(self):
        fusion = GatedMultiScaleFusion([8, 16], 12, mode="gated")
        out = fusion([torch.randn(2, 8, 7, 7), torch.randn(2, 16, 7, 7)])
        self.assertEqual(out.shape, (2, 12, 7, 7))

    def test_sum_fusion_is_the_plain_alternative(self):
        fusion = GatedMultiScaleFusion([8, 16], 24, mode="sum")
        out = fusion([torch.randn(2, 8, 7, 7), torch.randn(2, 16, 7, 7)])
        self.assertEqual(out.shape, (2, 24, 7, 7))

    def test_fusion_rejects_a_mismatched_channel_count(self):
        fusion = GatedMultiScaleFusion([8, 16], 12)
        with self.assertRaises(ValueError):
            fusion([torch.randn(2, 8, 7, 7), torch.randn(2, 99, 7, 7)])

    def test_global_branch_accepts_map_or_vector(self):
        branch = GlobalContextBranch(32, out_features=8, hidden=16)
        self.assertEqual(branch(torch.randn(3, 32, 7, 7)).shape, (3, 8))
        self.assertEqual(branch(torch.randn(3, 32)).shape, (3, 8))

    def test_global_branch_rejects_wrong_rank(self):
        branch = GlobalContextBranch(32, out_features=8, hidden=16)
        with self.assertRaises(ValueError):
            branch(torch.randn(3, 32, 7, 7, 1))


class TestDualHead(unittest.TestCase):
    def test_single_mode_has_no_auxiliary_head(self):
        head = DualHead(16, NUM_CLASSES, hidden=32, mode="single")
        self.assertIsNone(head.auxiliary)
        self.assertEqual(head(torch.randn(4, 16)).shape, (4, NUM_CLASSES))

    def test_dual_mode_sums_two_head_outputs(self):
        head = DualHead(16, NUM_CLASSES, hidden=32, mode="dual").eval()
        x = torch.randn(4, 16)
        with torch.no_grad():
            expected = head.primary(x) + head.auxiliary(x)
            self.assertTrue(torch.allclose(head(x), expected, atol=1e-6))

    def test_shared_mode_really_shares_weights(self):
        """The 'shared' control must be identical in forward, not just in shape."""
        head = DualHead(16, NUM_CLASSES, hidden=32, mode="shared").eval()
        self.assertIsNotNone(head.auxiliary)
        for (name, p), (name2, q) in zip(head.primary.named_parameters(),
                                         head.auxiliary.named_parameters()):
            self.assertEqual(name, name2)
            self.assertTrue(torch.equal(p, q), f"{name} differs between shared heads")
        x = torch.randn(4, 16)
        with torch.no_grad():
            self.assertTrue(torch.allclose(head(x), 2 * head.primary(x), atol=1e-6))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            DualHead(16, NUM_CLASSES, hidden=8, mode="trio")


class TestHybridSeedNetV2(unittest.TestCase):
    def setUp(self):
        self.cfg = no_pretrained(load_config(CONFIG))

    def test_forward_shape(self):
        model = HybridSeedNetV2.from_config(self.cfg, num_classes=NUM_CLASSES).eval()
        with torch.no_grad():
            out = model(torch.randn(2, 3, 224, 224))
        self.assertEqual(out.shape, (2, NUM_CLASSES))
        self.assertTrue(torch.isfinite(out).all())

    def test_bad_tap_index_fails_loudly(self):
        with self.assertRaises(ValueError):
            HybridSeedNetV2(NUM_CLASSES, taps=((99, 96),), pretrained=False)

    def test_tap_channel_mismatch_fails_loudly(self):
        with self.assertRaises(ValueError):
            HybridSeedNetV2(NUM_CLASSES, taps=((13, 111),), pretrained=False)

    def test_backbone_starts_frozen_and_unfreezes_on_request(self):
        model = HybridSeedNetV2.from_config(self.cfg, num_classes=NUM_CLASSES)
        frozen = [n for n, p in model.features.named_parameters() if not p.requires_grad]
        self.assertTrue(frozen, "phase 1 should freeze the early backbone blocks")
        model.unfreeze_all()
        self.assertTrue(all(p.requires_grad for p in model.features.parameters()))

    def test_every_ablation_variant_builds_and_backpropagates(self):
        raw = dict(self.cfg)
        for name, overrides in ABLATION_VARIANTS.items():
            with self.subTest(variant=name):
                cfg = apply_overrides(self.cfg, overrides)
                model = HybridSeedNetV2.from_config(cfg, num_classes=NUM_CLASSES).train()
                out = model(torch.randn(2, 3, 224, 224))
                self.assertEqual(out.shape, (2, NUM_CLASSES))
                out.sum().backward()
                got = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                self.assertTrue(got, f"{name} produced no gradients")

    def test_every_variant_differs_from_full_in_parameter_count(self):
        """An axis that changes nothing is not an axis.

        ``no_mish`` and ``no_label_smoothing`` are excluded: Mish is a
        parameter-free activation and label smoothing is a loss setting, so both
        legitimately leave the parameter count unchanged while still changing
        what the model computes.
        """
        parameter_free = {"full", "no_mish", "no_label_smoothing"}
        full = HybridSeedNetV2.from_config(self.cfg, num_classes=NUM_CLASSES)
        full_params = sum(p.numel() for p in full.parameters())
        for name, overrides in ABLATION_VARIANTS.items():
            if name in parameter_free:
                continue
            with self.subTest(variant=name):
                cfg = apply_overrides(self.cfg, overrides)
                model = HybridSeedNetV2.from_config(cfg, num_classes=NUM_CLASSES)
                self.assertNotEqual(
                    sum(p.numel() for p in model.parameters()), full_params,
                    f"variant {name} has the same parameter count as full",
                )

    def test_no_mish_really_uses_relu(self):
        """Parameter count is unchanged either way, so check the module type."""
        cfg = apply_overrides(self.cfg, {"model.v2.use_mish": False})
        model = HybridSeedNetV2.from_config(cfg, num_classes=NUM_CLASSES)
        self.assertFalse(any(isinstance(m, Mish) for m in model.modules()))
        self.assertTrue(any(isinstance(m, torch.nn.ReLU) for m in model.modules()))


class TestV2ForwardShapes(unittest.TestCase):
    """Every intermediate width the methodology section quotes, read off a real forward.

    The numbers are hard-coded on purpose. A torchvision release that changes the
    MobileNetV2 tap widths, or a config edit to ``fusion_channels``, has to break
    these tests rather than silently invalidate the write-up. The forward pass is
    instrumented with hooks rather than re-implemented, so every shape comes from
    the module that actually runs.
    """

    BATCH = 2
    IMAGE = 224
    SHALLOW_TAP_CHANNELS = 96
    DEEP_TAP_CHANNELS = 1280
    TEXTURE_FEATURES = 256
    GLOBAL_FEATURES = 128
    FUSION_CHANNELS = 256

    def setUp(self):
        self.cfg = no_pretrained(load_config(CONFIG))

    def _build(self, overrides=None):
        cfg = apply_overrides(self.cfg, overrides or {})
        return HybridSeedNetV2.from_config(cfg, num_classes=NUM_CLASSES).eval()

    @contextmanager
    def _trace(self, model):
        shapes = {}

        def record(name):
            def hook(_module, _inputs, output):
                shapes[name] = tuple(output.shape)

            return hook

        def record_input(name):
            def hook(_module, inputs):
                shapes[name] = tuple(inputs[0].shape)

            return hook

        handles = [
            model.features[13].register_forward_hook(record("tap_shallow")),
            model.features[18].register_forward_hook(record("tap_deep")),
            model.fusion.register_forward_hook(record("fused")),
            model.head.register_forward_pre_hook(record_input("head_in")),
        ]
        for i, aligner in enumerate(model.fusion.align):
            handles.append(aligner.register_forward_pre_hook(record_input(f"fusion_in_{i}")))
            handles.append(aligner.register_forward_hook(record(f"aligned_{i}")))
        for name, module in (
            ("texture", getattr(model, "texture", None)),
            ("global", getattr(model, "global_branch", None)),
            ("cbam", getattr(model, "cbam", None)),
        ):
            if module is not None:
                handles.append(module.register_forward_hook(record(name)))
        try:
            yield shapes
        finally:
            for handle in handles:
                handle.remove()

    def _forward(self, model):
        with self._trace(model) as shapes:
            with torch.no_grad():
                out = model(torch.randn(self.BATCH, 3, self.IMAGE, self.IMAGE))
        return shapes, out

    def test_full_model_intermediate_shapes(self):
        model = self._build()
        shapes, out = self._forward(model)

        self.assertEqual(
            shapes["tap_shallow"], (2, self.SHALLOW_TAP_CHANNELS, 14, 14)
        )
        self.assertEqual(shapes["tap_deep"], (2, self.DEEP_TAP_CHANNELS, 7, 7))
        self.assertEqual(shapes["texture"], (2, self.TEXTURE_FEATURES))
        self.assertEqual(shapes["global"], (2, self.GLOBAL_FEATURES))

        self.assertEqual(shapes["fusion_in_0"], (2, self.SHALLOW_TAP_CHANNELS, 7, 7))
        self.assertEqual(shapes["fusion_in_1"], (2, self.DEEP_TAP_CHANNELS, 7, 7))
        self.assertEqual(shapes["fusion_in_2"], (2, self.FUSION_CHANNELS, 7, 7))
        for i in range(3):
            self.assertEqual(shapes[f"aligned_{i}"], (2, self.FUSION_CHANNELS, 7, 7))

        self.assertEqual(shapes["fused"], (2, self.FUSION_CHANNELS, 7, 7))
        self.assertEqual(shapes["cbam"], (2, self.FUSION_CHANNELS, 7, 7))
        self.assertEqual(shapes["head_in"], (2, 640))
        self.assertEqual(tuple(out.shape), (2, NUM_CLASSES))
        self.assertTrue(torch.isfinite(out).all())

    def test_head_width_is_the_sum_of_its_three_streams(self):
        """640 = 256 fused + 256 texture + 128 global, and every term is removable."""
        widths = {
            "full": 640,
            "no_texture_stream": 384,
            "no_global_branch": 512,
        }
        for name, expected in widths.items():
            with self.subTest(variant=name):
                overrides = ABLATION_VARIANTS[name]
                shapes, out = self._forward(self._build(overrides))
                self.assertEqual(shapes["head_in"], (2, expected))
                self.assertEqual(tuple(out.shape), (2, NUM_CLASSES))

    def test_toggle_variants_still_reach_the_head(self):
        """A toggle that changes a channel count must not break anything downstream."""
        cases = {
            "no_multi_tap": (2, 640),
            "no_texture_stream": (2, 384),
            "no_global_branch": (3, 512),
            "no_gated_fusion": (3, 640),
            "no_cbam": (3, 640),
        }
        for name, (n_fusion_inputs, head_width) in cases.items():
            with self.subTest(variant=name):
                model = self._build(ABLATION_VARIANTS[name])
                shapes, out = self._forward(model)
                self.assertEqual(
                    sum(k.startswith("fusion_in_") for k in shapes), n_fusion_inputs
                )
                self.assertEqual(shapes["fused"], (2, self.FUSION_CHANNELS, 7, 7))
                self.assertEqual(shapes["head_in"], (2, head_width))
                self.assertEqual(tuple(out.shape), (2, NUM_CLASSES))
                self.assertTrue(torch.isfinite(out).all())
                if name == "no_cbam":
                    self.assertNotIn("cbam", shapes)

    def test_disabled_streams_are_removed_not_zero_fed(self):
        """A branch left in place and fed zeros would make the ablation meaningless."""
        self.assertIsNone(self._build(ABLATION_VARIANTS["no_texture_stream"]).texture)
        self.assertIsNone(self._build(ABLATION_VARIANTS["no_global_branch"]).global_branch)
        self.assertIsNone(
            getattr(self._build(ABLATION_VARIANTS["no_cbam"]), "cbam", None)
        )
        single_tap = self._build(ABLATION_VARIANTS["no_multi_tap"])
        self.assertEqual(single_tap.taps, ((18, self.DEEP_TAP_CHANNELS),))
        self.assertEqual(len(single_tap.tap_blocks), 0)


class TestFusionGateSemantics(unittest.TestCase):
    """The gate is a plain multiplicative spatial gate, not a residual one.

    Worth pinning separately: a ``x * (1 + g_c * g_s)`` form is a different
    function, and the two are indistinguishable from the output shape alone.
    """

    def _reference(self, fusion, feats):
        with torch.no_grad():
            aligned = [align(f) for align, f in zip(fusion.align, feats)]
            gate = fusion.spatial_gate(torch.cat(aligned, dim=1))
            merged = (gate * torch.stack(aligned, dim=0)).sum(dim=0)
            return merged * fusion.channel_gate(merged)

    def test_spatial_gate_is_applied_before_the_sum_and_channel_gate_after(self):
        fusion = GatedMultiScaleFusion([4, 8], 4, mode="gated").eval()
        feats = [torch.randn(2, 4, 7, 7), torch.randn(2, 8, 7, 7)]
        self.assertTrue(torch.allclose(fusion(feats), self._reference(fusion, feats), atol=1e-5))

    def test_gate_is_not_the_residual_one_plus_form(self):
        fusion = GatedMultiScaleFusion([4, 8], 4, mode="gated").eval()
        feats = [torch.randn(2, 4, 7, 7), torch.randn(2, 8, 7, 7)]
        with torch.no_grad():
            aligned = [align(f) for align, f in zip(fusion.align, feats)]
            gate = fusion.spatial_gate(torch.cat(aligned, dim=1))
            residual = torch.stack(aligned, dim=0).sum(dim=0)
            residual = residual * (1 + fusion.channel_gate(residual) * gate)
        self.assertFalse(
            torch.allclose(fusion(feats), residual, atol=1e-3),
            "fusion collapsed onto the residual gate form",
        )


class TestFactory(unittest.TestCase):
    def test_registry_contains_v1_v2_and_baselines(self):
        self.assertIn("hybridseednet_v1", MODEL_NAMES)
        self.assertIn("hybridseednet_v2", MODEL_NAMES)
        self.assertGreaterEqual(len(BASELINE_NAMES), 6)
        self.assertEqual(len(set(MODEL_NAMES)), len(MODEL_NAMES), "duplicate registry entry")

    def test_transformer_baselines_are_registered(self):
        for name in ("swin_t", "maxvit_t"):
            with self.subTest(model=name):
                self.assertIn(name, BASELINE_NAMES)

    def test_transformer_baselines_replace_the_head_correctly(self):
        """Pin the two head-replacement exceptions in build_baseline.

        MaxViT's classifier is a 6-block Sequential ending in a bias-free
        Linear. Indexing it positionally (classifier[1], the MobileNetV2
        pattern) replaces the Flatten instead and only fails at the first
        forward pass, with a shape error rather than a clear message. These
        tests assert the classifier structure and a real forward pass so a
        torchvision change surfaces here.
        """
        cfg = no_pretrained(load_config(CONFIG))
        cases = {
            # (module path to the final classifier, expected input width)
            "swin_t": ("head", 768),
            "maxvit_t": ("classifier", 512),
        }
        for name, (attr, in_features) in cases.items():
            with self.subTest(model=name):
                model = build_model(cfg, num_classes=NUM_CLASSES, model_name=name)
                model.eval()
                final = getattr(model, attr)
                if isinstance(final, torch.nn.Linear):
                    self.assertEqual(final.in_features, in_features)
                    self.assertEqual(final.out_features, NUM_CLASSES)
                else:
                    self.assertEqual(final[-1].in_features, in_features)
                    self.assertEqual(final[-1].out_features, NUM_CLASSES)
                    # MaxViT's pretrained head is bias-free; replacing it with a
                    # biased layer would silently change the parameter count.
                    self.assertFalse(
                        final[-1].bias, "MaxViT head Linear must stay bias-free"
                    )
                with torch.no_grad():
                    out = model(torch.randn(1, 3, 224, 224))
                self.assertEqual(tuple(out.shape), (1, NUM_CLASSES))

    def test_unknown_model_raises_with_the_valid_options(self):
        cfg = no_pretrained(load_config(CONFIG))
        with self.assertRaises(ValueError) as ctx:
            build_model(cfg, num_classes=NUM_CLASSES, model_name="resnet_9000")
        self.assertIn("hybridseednet_v2", str(ctx.exception))

    def test_every_registered_model_builds_without_pretrained_weights(self):
        cfg = no_pretrained(load_config(CONFIG))
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(cfg, num_classes=NUM_CLASSES, model_name=name)
                self.assertTrue(any(p.requires_grad for p in model.parameters()))

    def test_build_model_honours_cfg_model_name(self):
        cfg = no_pretrained(load_config(CONFIG))
        cfg.model.name = "hybridseednet_v1"
        self.assertIsInstance(build_model(cfg, num_classes=NUM_CLASSES), torch.nn.Module)

    def test_count_parameters_and_unfreeze_helpers(self):
        from hybridseednet.models.factory import count_parameters, unfreeze_all

        cfg = no_pretrained(load_config(CONFIG))
        model = build_model(cfg, num_classes=NUM_CLASSES, model_name="hybridseednet_v2")
        total, trainable = count_parameters(model)
        self.assertGreater(total, trainable, "phase 1 should have frozen parameters")
        unfreeze_all(model)
        self.assertEqual(count_parameters(model)[1], total)

    def test_every_baseline_freezes_its_backbone_in_phase_1(self):
        """Baselines must follow the same two-phase schedule as HybridSeedNet.

        They previously froze nothing, so they optimised every parameter from
        epoch 1 while the HybridSeedNet models trained only their head and a
        partial backbone for the first ten epochs. That handed each baseline a
        larger optimisation budget than the model it was being compared against,
        and made the epoch-11 log line announce an unfreeze that had never
        happened. Freezing must cover the pretrained feature extractor while
        leaving the newly-installed head trainable, and unfreeze_all() must
        release the rest at training.unfreeze_epoch.
        """
        from hybridseednet.models.factory import count_parameters, unfreeze_all

        cfg = no_pretrained(load_config(CONFIG))
        for name in BASELINE_NAMES:
            with self.subTest(model=name):
                model = build_model(cfg, num_classes=NUM_CLASSES, model_name=name)
                total, trainable = count_parameters(model)

                self.assertGreater(total, trainable, f"{name} froze nothing in phase 1")
                self.assertGreater(trainable, 0, f"{name} left nothing trainable")
                # A head, not a backbone: every replaced classifier here has
                # under 20k parameters against millions of frozen features.
                self.assertLess(
                    trainable, 20_000,
                    f"{name} phase 1 trains {trainable} params — that is more than a head",
                )
                # The trainable set must actually contain the 8-way classifier,
                # i.e. the head we installed rather than some stray layer.
                head_params = [
                    p for p in model.parameters()
                    if p.requires_grad and p.shape[0] == NUM_CLASSES
                ]
                self.assertTrue(head_params, f"{name} head is not trainable in phase 1")

                unfreeze_all(model)
                self.assertEqual(
                    count_parameters(model)[1], total,
                    f"{name} unfreeze_all did not release the whole model",
                )

    def test_phase_1_is_uniform_across_the_whole_registry(self):
        """Every model, not just the baselines, must show a frozen phase 1."""
        from hybridseednet.models.factory import count_parameters

        cfg = no_pretrained(load_config(CONFIG))
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(cfg, num_classes=NUM_CLASSES, model_name=name)
                total, trainable = count_parameters(model)
                self.assertGreater(
                    total, trainable,
                    f"{name} starts fully unfrozen, so it has no phase 1 at all",
                )
                self.assertGreater(trainable, 0)


if __name__ == "__main__":
    unittest.main()
