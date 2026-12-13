"""CPU checks for the dense adapter's one-call-per-batch assumption."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sparbliteration.toolkit.capture_groups import capture_group


class CaptureGroup(unittest.TestCase):
    def setUp(self):
        self.writer = torch.nn.Identity()
        self.second_layer = torch.nn.Identity()
        self.norm = torch.nn.Identity()
        self.runtime = SimpleNamespace(layers=[self.writer, self.second_layer],
                                       final_norm=self.norm,
                                       writers={'mlp.down_proj.weight': self.writer})
        self.x = torch.arange(12).reshape(2, 3, 2).float()

    def capture(self, forward, selected_anchors=(2,)):
        self.runtime.forward_model = forward
        with patch('sparbliteration.toolkit.engine._encode', return_value={'x': self.x}):
            return capture_group(self.runtime, [{}, {}], False, list(selected_anchors))

    def assertNoHooksRemain(self):
        for module in (self.writer, self.second_layer, self.norm):
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_single_visit_preserves_prompt_order_and_last_token(self):
        result = self.capture(
            lambda x, **kw: self.norm(self.second_layer(self.writer(x) + 1) + 2),
            selected_anchors=(1, 2),
        )
        torch.testing.assert_close(result['mlp.down_proj.weight'], self.x[:, -1])
        torch.testing.assert_close(result['resid/1'], self.x[:, -1] + 1)
        torch.testing.assert_close(result['resid/2'], self.x[:, -1] + 3)
        self.assertNoHooksRemain()

    def test_rejects_reordered_partial_calls(self):
        def forward(x, **kw):
            # The model restores prompt order, but the hook observes row 1 first.
            last = self.writer(x[1:])
            first = self.writer(x[:1])
            return self.norm(self.second_layer(torch.cat([first, last])))

        with self.assertRaisesRegex(ValueError, r'mlp\.down_proj\.weight.*2 calls'):
            self.capture(forward)
        self.assertNoHooksRemain()

    def test_repeated_full_batch_writer(self):
        def forward(x, **kw):
            for _ in range(3):
                x = self.writer(x)
            return self.norm(self.second_layer(x))

        with self.assertRaisesRegex(ValueError, r'mlp\.down_proj\.weight.*3 calls'):
            self.capture(forward)
        self.assertNoHooksRemain()

    def test_skipped_writer(self):
        with self.assertRaisesRegex(ValueError, r'mlp\.down_proj\.weight.*0 calls'):
            self.capture(lambda x, **kw: self.norm(self.second_layer(x)))
        self.assertNoHooksRemain()

    def test_repeated_anchor(self):
        with self.assertRaisesRegex(ValueError, 'resid/2.*2 calls'):
            self.capture(lambda x, **kw: self.norm(self.norm(self.second_layer(self.writer(x)))))
        self.assertNoHooksRemain()

    def test_repeated_intermediate_anchor(self):
        def forward(x, **kw):
            x = self.writer(x)
            x = self.second_layer(x)
            x = self.second_layer(x)
            return self.norm(x)

        with self.assertRaisesRegex(ValueError, 'resid/1.*2 calls'):
            self.capture(forward, selected_anchors=(1, 2))
        self.assertNoHooksRemain()


if __name__ == '__main__':
    unittest.main()
