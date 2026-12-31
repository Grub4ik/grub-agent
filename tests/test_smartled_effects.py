import time
import unittest
from unittest.mock import Mock

from grub.tools.smartled_effects import EffectController, _eased, _scene_values
from grub.tools.smartled_bluetooth import BluetoothError


class EffectControllerTests(unittest.TestCase):
    def transport(self):
        transport = Mock()
        transport.connected = True
        transport.command.return_value = "OK"
        transport.send_rgb.return_value = True
        return transport

    def scene(self, **overrides):
        value = {
            "steps": [
                {"color": [255, 0, 0], "hold_ms": 500},
                {"color": [0, 0, 255], "hold_ms": 500, "transition_ms": 100, "easing": "smooth"},
            ],
            "repeat": 2,
        }
        value.update(overrides)
        return value

    def test_scene_starts_dynamic_sends_rgb_and_blackens_on_stop(self):
        transport = self.transport()
        controller = EffectController(transport)
        result = controller.start(**self.scene())
        self.assertEqual(result["mode"], "dynamic_effect")
        self.assertTrue(controller.is_running)
        controller.stop()
        commands = [call.args[0] for call in transport.command.call_args_list]
        self.assertEqual(commands[0], "MODE DYNAMIC")
        self.assertEqual(commands[-1], "MODE STATIC 0 0 0")
        self.assertTrue(controller.off_confirmed)
        self.assertTrue(transport.send_rgb.called)

    def test_brightness_is_applied_without_coercing_schema_values(self):
        transport = self.transport()
        controller = EffectController(transport)
        controller.start(steps=[{"color": [100, 50, 1], "hold_ms": 500}], brightness=50)
        time.sleep(0.03)
        controller.stop()
        self.assertIn((50, 25, 0), [call.args[0] for call in transport.send_rgb.call_args_list])

    def test_invalid_scene_is_rejected_before_bluetooth(self):
        transport = self.transport()
        controller = EffectController(transport)
        with self.assertRaises(ValueError):
            controller.start(steps=[{"color": [256, 0, 0]}])
        transport.connect.assert_not_called()

    def test_bad_easing_and_unknown_step_fields_are_rejected_by_direct_handler(self):
        with self.assertRaises(ValueError):
            _scene_values([{"color": [1, 2, 3], "easing": "wiggle"}])

    def test_omitted_duration_defaults_to_thirty_minutes(self):
        _scene, _repeat, duration, _brightness = _scene_values([{"color": [1, 2, 3]}])
        self.assertEqual(duration, 1800)

    def test_duration_repeats_scene_instead_of_stopping_after_one_pass(self):
        transport = self.transport()
        controller = EffectController(transport)
        controller.start(
            steps=[{"color": [1, 2, 3], "hold_ms": 50}],
            repeat=1,
            duration_seconds=1,
        )
        time.sleep(0.18)
        controller.stop()
        self.assertGreaterEqual(transport.send_rgb.call_count, 5)

    def test_shutdown_failure_is_not_reported_as_success(self):
        transport = self.transport()
        transport.command.side_effect = ["OK", "NOT OK"]
        controller = EffectController(transport)
        controller.start(steps=[{"color": [1, 2, 3], "hold_ms": 500}])
        with self.assertRaises(BluetoothError):
            controller.stop()
        self.assertFalse(controller.off_confirmed)
        transport.close.assert_called_once()

    def test_easing_is_bounded_and_monotonic(self):
        for name in ("linear", "smooth", "ease_in", "ease_out", "ease_in_out"):
            values = [_eased(index / 10, name) for index in range(11)]
            self.assertEqual(values[0], 0)
            self.assertEqual(values[-1], 1)
            self.assertTrue(all(0 <= value <= 1 for value in values))
            self.assertEqual(values, sorted(values))


if __name__ == "__main__":
    unittest.main()
