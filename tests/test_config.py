"""Config loading, dotted overrides, and copy-on-write semantics."""
from __future__ import annotations

import unittest

from hybridseednet.utils.config import Config, apply_overrides, load_config

DEFAULT = "configs/default.yaml"
LEGACY = "configs/legacy_random.yaml"


class TestLoadConfig(unittest.TestCase):
    def test_attribute_and_item_access_agree(self):
        cfg = load_config(DEFAULT)
        self.assertEqual(cfg.training.max_epochs, cfg["training"]["max_epochs"])

    def test_nested_access(self):
        cfg = load_config(DEFAULT)
        self.assertIsInstance(cfg.model.v2, Config)
        self.assertIsInstance(cfg.model.v2.use_cbam, bool)

    def test_missing_key_raises_attribute_error_not_key_error(self):
        cfg = load_config(DEFAULT)
        with self.assertRaises(AttributeError):
            cfg.training.definitely_not_a_setting

    def test_string_override_is_parsed_to_a_bool(self):
        cfg = load_config(DEFAULT, overrides=["model.pretrained=false"])
        self.assertIs(cfg.model.pretrained, False)

    def test_numeric_and_list_overrides(self):
        cfg = load_config(DEFAULT, overrides=[
            "training.max_epochs=7",
            "training.seeds=[1, 2]",
        ])
        self.assertEqual(cfg.training.max_epochs, 7)
        self.assertEqual(list(cfg.training.seeds), [1, 2])

    def test_override_can_create_a_missing_branch(self):
        cfg = load_config(DEFAULT, overrides=["brand.new.nested.key=5"])
        self.assertEqual(cfg.brand.new.nested.key, 5)

    def test_malformed_override_raises(self):
        with self.assertRaises(ValueError):
            load_config(DEFAULT, overrides=["not_a_key_value_pair"])

    def test_legacy_config_still_loads(self):
        """The historical comparison config must keep working."""
        cfg = load_config(LEGACY)
        self.assertEqual(cfg.data.split_strategy, "legacy_random")


class TestApplyOverrides(unittest.TestCase):
    def test_returns_a_config_not_a_plain_dict(self):
        cfg = apply_overrides(load_config(DEFAULT), {"model.pretrained": False})
        self.assertIsInstance(cfg, Config)
        self.assertIs(cfg.model.pretrained, False)

    def test_does_not_mutate_the_source(self):
        source = load_config(DEFAULT)
        apply_overrides(source, {"model.pretrained": False, "training.max_epochs": 1})
        self.assertIs(source.model.pretrained, True)
        self.assertNotEqual(source.training.max_epochs, 1)

    def test_nested_overrides_are_independent_between_calls(self):
        base = load_config(DEFAULT)
        a = apply_overrides(base, {"model.v2.use_cbam": False})
        b = apply_overrides(base, {"model.v2.use_cbam": True})
        self.assertIs(a.model.v2.use_cbam, False)
        self.assertIs(b.model.v2.use_cbam, True)
        self.assertIs(base.model.v2.use_cbam, True)

    def test_deeply_nested_lists_are_not_shared_between_copies(self):
        base = load_config(DEFAULT)
        a = apply_overrides(base, {})
        a.training.seeds.append(999)
        self.assertNotIn(999, list(base.training.seeds))


class TestDefaultConfigSanity(unittest.TestCase):
    """Invariants the rest of the code relies on being present and coherent."""

    def setUp(self):
        self.cfg = load_config(DEFAULT)

    def test_split_strategy_is_the_leakage_free_one(self):
        self.assertEqual(self.cfg.data.split_strategy, "grouped")

    def test_headline_model_is_v2(self):
        self.assertEqual(self.cfg.model.name, "hybridseednet_v2")

    def test_three_seeds_are_configured(self):
        self.assertEqual(len(self.cfg.training.seeds), 3)
        self.assertEqual(sorted(self.cfg.training.seeds), [42, 1337, 2024])

    def test_split_ratios_sum_to_one(self):
        total = sum(self.cfg.data.splits[k] for k in ("train", "val", "test"))
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_all_eight_ablation_axes_are_present(self):
        v2 = self.cfg.model.v2
        for key in ("use_multi_tap", "use_texture_stream", "use_global_branch",
                    "use_gated_fusion", "use_cbam", "use_mish", "use_dual_head"):
            self.assertIsInstance(getattr(v2, key), bool, f"missing axis {key}")
        self.assertIsInstance(self.cfg.model.label_smoothing, float)

    def test_every_v2_toggle_is_on_by_default(self):
        """`full` must mean every component present, or the ablation is inverted."""
        v2 = self.cfg.model.v2
        for key in ("use_multi_tap", "use_texture_stream", "use_global_branch",
                    "use_gated_fusion", "use_cbam", "use_mish", "use_dual_head"):
            self.assertTrue(getattr(v2, key), f"{key} defaults to off")

    def test_leaking_config_section_is_spelled_correctly(self):
        """Regression: this was `leeding`, which silently disabled the audit."""
        self.assertTrue(hasattr(self.cfg.data, "leaking"))
        self.assertFalse(hasattr(self.cfg.data, "leeding"))

    def test_checkpoint_selection_is_macro_f1(self):
        from hybridseednet.training.experiment import SELECTION_METRIC

        self.assertEqual(SELECTION_METRIC, "macro_f1")

    def test_bootstrap_iterations_are_set(self):
        self.assertGreater(self.cfg.evaluation.bootstrap_iterations, 0)

    def test_sa_temperatures_are_ordered(self):
        grouping = self.cfg.data.grouping
        self.assertGreater(grouping.split_sa_temp_start, grouping.split_sa_temp_end)


if __name__ == "__main__":
    unittest.main()
