#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import Mock

import pygame
import pytest

from gym_hil.wrappers.intervention_utils import GamepadController, load_controller_config


def test_load_controller_config():
    """Test that load_controller_config loads correctly."""
    # Test loading default controller with no config_path (should use bundled config)
    config = load_controller_config("default")

    assert config is not None
    assert isinstance(config, dict)
    assert "axes" in config
    assert "buttons" in config
    assert "axis_inversion" in config

    # Test loading existing controller with no config_path (should use bundled config)
    xbox_config = load_controller_config("Xbox 360 Controller")
    assert xbox_config is not None
    assert isinstance(xbox_config, dict)
    assert "axes" in xbox_config
    assert "buttons" in xbox_config
    assert "axis_inversion" in xbox_config

    # Test loading Logitech RumblePad 2 USB controller from bundled config
    rumblepad_config = load_controller_config("Logitech RumblePad 2 USB")
    assert rumblepad_config is not None
    assert isinstance(rumblepad_config, dict)
    assert "axes" in rumblepad_config
    assert "buttons" in rumblepad_config
    assert "axis_inversion" in rumblepad_config

    # Test loading non-existent controller returns default
    unknown_config = load_controller_config("Unknown Controller")
    assert unknown_config == config

    # Test that when config_path is None, it falls back to bundled package config
    config_with_none = load_controller_config("default", None)
    assert config_with_none == config


@pytest.fixture
def gamepad(monkeypatch):
    controller = GamepadController()
    controller.joystick = Mock()
    controller.joystick.get_instance_id.return_value = 0
    controller.joystick.get_button.return_value = False

    def send(event_type, instance_id=0, **kwargs):
        event = pygame.event.Event(event_type, instance_id=instance_id, **kwargs)
        monkeypatch.setattr(pygame.event, "get", lambda: [event])
        controller.update()
        return controller.gripper_command()

    return controller, send


def test_gamepad_trigger_axes_override_stick_buttons(gamepad):
    controller, send = gamepad
    controller.controller_config = load_controller_config("Xbox 360 Controller")
    controller.controller_config["axes"].update(lt=2, rt=5)

    assert send(pygame.JOYBUTTONDOWN, button=9) == "no-op"
    assert send(pygame.JOYAXISMOTION, axis=2, value=0.9) == "close"
    assert send(pygame.JOYBUTTONUP, button=9) == "close"
    assert send(pygame.JOYAXISMOTION, axis=5, value=1.0) == "no-op"
    assert send(pygame.JOYAXISMOTION, axis=2, value=-1.0) == "open"
    assert send(pygame.JOYAXISMOTION, axis=5, value=0.5) == "no-op"


def test_gamepad_can_mix_trigger_axes_and_buttons(gamepad):
    controller, send = gamepad
    controller.controller_config = load_controller_config("default")
    controller.controller_config["axes"]["lt"] = 4
    controller.controller_config["axis_inversion"]["lt"] = True

    assert send(pygame.JOYAXISMOTION, instance_id=1, axis=4, value=-1.0) == "no-op"
    assert send(pygame.JOYAXISMOTION, axis=4, value=-1.0) == "close"
    assert send(pygame.JOYAXISMOTION, axis=4, value=1.0) == "no-op"
    assert send(pygame.JOYBUTTONDOWN, button=7) == "open"
    assert send(pygame.JOYBUTTONUP, button=7) == "no-op"
