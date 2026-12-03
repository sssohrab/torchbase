from torchbase.utils.session import TrainingConfigSessionDict
from torchbase.utils.session import is_custom_scalar_logging_layout_valid
from torchbase.utils.session import RandomnessGeneratorStates

import unittest
from copy import deepcopy

import torch
import numpy as np
import random

import json
import tempfile
import os


class CustomScalarLoggingLayoutValidityUnitTest(unittest.TestCase):
    def test_custom_scalar_logging_layout_valid(self):
        layout = {
            'Loss': {
                'Loss (train vs val)': ['Multiline', ['training/loss/epochs', 'validation-valid/loss/epochs']],
                'Loss valid (with and without aug)': ['Line', ['validation-valid/loss/epochs',
                                                               'validation-valid_with_augmentation/loss/epochs']],
                'Recall valid (with and without aug)': ['Line', ['validation-valid/recall/epochs',
                                                                 'validation-valid_with_augmentation/recall/epochs'
                                                                 ]]
            }
        }

        self.assertTrue(is_custom_scalar_logging_layout_valid(layout,
                                                              validation_dataset_names=("valid",
                                                                                        "valid_with_augmentation"),
                                                              metric_names=("precision", "recall")))

    def test_custom_scalar_logging_layout_invalid_wrong_set_name(self):
        layout = {
            'Loss': {
                'Loss (train vs val)': ['Multiline', ['train/loss/epochs', 'validation-valid/loss/epochs']],
                'Loss valid (with and without aug)': ['Line', ['validation-valid/loss/epochs',
                                                               'validation-valid_with_augmentation/loss/epochs']],

            }
        }

        self.assertFalse(is_custom_scalar_logging_layout_valid(layout,
                                                               validation_dataset_names=("valid",
                                                                                         "valid_with_augmentation"),
                                                               metric_names=("precision", "recall")))

    def test_custom_scalar_logging_layout_invalid_non_existing_metric(self):
        layout = {
            'Loss': {
                'Loss (train vs val)': ['Multiline', ['training/loss/epochs', 'validation-valid/loss/epochs']],
                'Loss valid (with and without aug)': ['Line', ['validation-valid/loss/epochs',
                                                               'validation-valid_with_augmentation/loss/epochs']],
                'AUC valid (with and without aug)': ['Line', ['validation-valid/AUC/epochs',
                                                              'validation-valid_with_augmentation/AUC/epochs'
                                                              ]]
            }
        }

        self.assertFalse(is_custom_scalar_logging_layout_valid(layout,
                                                               validation_dataset_names=("valid",
                                                                                         "valid_with_augmentation"),
                                                               metric_names=("precision", "recall")))


class TrainingConfigSessionDictUnitTest(unittest.TestCase):

    def setUp(self):
        self.base = {"device_name": "cpu", "num_epochs": 1, "mini_batch_size": 3, "learning_rate": 0.01}

    def test_defaults_do_not_mutate_input(self):
        original = deepcopy(self.base)
        config = TrainingConfigSessionDict(self.base)
        self.assertEqual(self.base, original)
        self.assertEqual(config.weight_decay, 0.0)
        self.assertEqual(config.dataloader_num_workers, 0)
        self.assertEqual(config.checkpoint_interval, 100)
        self.assertIsNone(config.loss_function_params)
        self.assertIsNone(config.max_grad_norm)
        self.assertIsNone(config.scheduler_interval)
        self.assertIsNone(config.scheduler_monitor)
        self.assertEqual(config.accumulation_steps, 1)
        self.assertIsNone(config.debug)

    def test_nested_parameters_and_export_are_independent(self):
        self.base["loss_function_params"] = {"weights": [1.0, 2.0], "options": {"reduction": "mean"}}
        original = deepcopy(self.base)
        first = TrainingConfigSessionDict(self.base)
        second = TrainingConfigSessionDict(self.base)
        first.loss_function_params["weights"].append(3.0)
        first.loss_function_params["options"]["reduction"] = "sum"
        self.assertEqual(self.base, original)
        self.assertEqual(second.loss_function_params, original["loss_function_params"])
        exported = second.to_dict()
        exported["loss_function_params"]["weights"].clear()
        self.assertEqual(second.loss_function_params, original["loss_function_params"])
        self.base["loss_function_params"]["weights"].clear()
        self.assertEqual(second.loss_function_params, original["loss_function_params"])

    def test_json_round_trip_includes_every_field(self):
        config = TrainingConfigSessionDict({**self.base, "weight_decay": 0.1, "dataloader_num_workers": 2,
                                           "checkpoint_interval": 7,
                                           "max_grad_norm": 0.5,
                                           "accumulation_steps": 4,
                                           "loss_function_params": {"weights": [1.0, 2.0], "option": None}})
        saved = json.loads(json.dumps(config.to_dict()))
        self.assertEqual(TrainingConfigSessionDict(saved).to_dict(), config.to_dict())

    def test_unknown_fields_are_rejected_without_mutation(self):
        for key in ("learning_raet", "custom_setting", "to_dict", "is_valid"):
            config = {**self.base, key: 1}
            original = deepcopy(config)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                TrainingConfigSessionDict(config)
            self.assertEqual(config, original)

    def test_each_required_field_is_reported_without_mutation(self):
        for key in self.base:
            config = {name: value for name, value in self.base.items() if name != key}
            original = deepcopy(config)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                TrainingConfigSessionDict(config)
            self.assertEqual(config, original)

    def test_invalid_fields_are_named(self):
        invalid_values = {
            "device_name": [None, 1, ""],
            "num_epochs": [None, 0, -1, 1.5, True],
            "mini_batch_size": [None, 0, -1, 1.5, True],
            "learning_rate": [None, 0.0, -0.1, 1, True, float("nan"), float("inf")],
            "weight_decay": [None, -0.1, 1, True, float("nan"), float("inf")],
            "dataloader_num_workers": [None, -1, 1.5, True],
            "checkpoint_interval": [None, 0, -1, 1.5, True],
            "loss_function_params": [1, [], "mean"],
            "max_grad_norm": [0, -0.5, True, "1", float("nan"), float("inf"), 10**400],
            "accumulation_steps": [None, 0, -1, True, 2.0, "2"],
        }
        for key, values in invalid_values.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    TrainingConfigSessionDict({**self.base, key: value})

    def test_non_dictionary_input_is_rejected(self):
        for value in (None, [], "config", 1):
            with self.subTest(value=value), self.assertRaises(TypeError):
                TrainingConfigSessionDict(value)

    def test_debug_options_validate_and_round_trip(self):
        debug = {"seed": 7, "deterministic": True, "max_batches": 3}
        config = TrainingConfigSessionDict({**self.base, "debug": debug})
        self.assertEqual(debug, {"seed": 7, "deterministic": True, "max_batches": 3})
        debug["seed"] = 8
        saved = json.loads(json.dumps(config.to_dict()))
        self.assertEqual(saved["debug"]["seed"], 7)
        self.assertEqual(TrainingConfigSessionDict(saved).to_dict(), saved)
        for value in (False, {"deterministic": 1}, {"check_outputs": "true"}, {"seed": -1}, {"seed": True},
                      {"seed": 2**32}, {"max_batches": 0}, {"overfit_batches": True}, {"max_batches": 1.5},
                      {"capture_failure": 1},
                      {"max_batches": 1, "overfit_batches": 2}, {"unknown": True}):
            with self.subTest(debug=value), self.assertRaisesRegex(ValueError, "debug"):
                TrainingConfigSessionDict({**self.base, "debug": value})

    def test_scheduler_monitor_is_validated_and_copied(self):
        monitor = {"dataset": "valid", "metric": "loss", "aggregation": "batch_mean"}
        config = TrainingConfigSessionDict({**self.base, "scheduler_interval": "epoch", "scheduler_monitor": monitor})
        monitor["dataset"] = "changed"
        saved = json.loads(json.dumps(config.to_dict()))
        self.assertEqual(saved["scheduler_monitor"]["dataset"], "valid")
        self.assertEqual(TrainingConfigSessionDict(saved).to_dict(), saved)

        for value in ({}, [], {**monitor, "metric": ""}, {**monitor, "aggregation": "iterations"}):
            with self.subTest(monitor=value), self.assertRaisesRegex(ValueError, "scheduler_monitor"):
                TrainingConfigSessionDict({**self.base, "scheduler_interval": "epoch", "scheduler_monitor": value})
        with self.assertRaisesRegex(ValueError, "scheduler_monitor"):
            TrainingConfigSessionDict({**self.base, "scheduler_interval": "update", "scheduler_monitor": monitor})
        for value in (True, "batch", []):
            with self.subTest(interval=value), self.assertRaisesRegex(ValueError, "scheduler_interval"):
                TrainingConfigSessionDict({**self.base, "scheduler_interval": value})

    def test_is_valid_after_editing_a_field(self):
        config = TrainingConfigSessionDict(self.base)
        config.num_epochs = 0
        self.assertFalse(config.is_valid())
        config.num_epochs = 2
        self.assertTrue(config.is_valid())

    def test_checkpoint_interval_validation_and_round_trip(self):
        base = {"device_name": "cpu", "num_epochs": 1, "mini_batch_size": 3, "learning_rate": 0.01}
        self.assertEqual(TrainingConfigSessionDict(dict(base)).checkpoint_interval, 100)
        self.assertEqual(TrainingConfigSessionDict({**base, "checkpoint_interval": 7}).to_dict()["checkpoint_interval"], 7)
        for invalid in (0, -1, 1.5, True, "100", None):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                TrainingConfigSessionDict({**base, "checkpoint_interval": invalid})

    def test_correct_input(self):
        config_session = {
            "device_name": "cpu",
            "num_epochs": 10,
            "mini_batch_size": 3,
            "learning_rate": 0.001,
            "weight_decay": 1e-6,
            "dataloader_num_workers": 0,
            "loss_function_params": None,
        }
        config_session = TrainingConfigSessionDict(config_session)
        self.assertTrue(config_session.is_valid())

    def test_missing_necessary_field(self):
        config_session = {
            "device_name": "cpu",
            "num_epochs": 10,
            "mini_batch_size": 3,
            "weight_decay": 1e-6,
            "dataloader_num_workers": 0,
            "loss_function_params": None,
        }
        with self.assertRaises(ValueError):
            TrainingConfigSessionDict(config_session)


class RandomnessGeneratorStatesUnitTest(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.rng_states_path = os.path.join(self.temp_dir.name, "rng_states.json")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_save_load_apply(self):
        rng1 = RandomnessGeneratorStates()
        rng1.save(self.rng_states_path)

        torch_rand1 = torch.rand(3).tolist()
        np_rand1 = np.random.rand(3).tolist()
        py_rand1 = [random.random() for _ in range(3)]

        torch.manual_seed(999)
        np.random.seed(999)
        random.seed(999)

        rng2 = RandomnessGeneratorStates.load(self.rng_states_path)
        rng2.apply()

        torch_rand2 = torch.rand(3).tolist()
        np_rand2 = np.random.rand(3).tolist()
        py_rand2 = [random.random() for _ in range(3)]

        self.assertEqual(torch_rand1, torch_rand2)
        self.assertEqual(np_rand1, np_rand2)
        self.assertEqual(py_rand1, py_rand2)

    def test_fresh_state_is_different(self):
        rng_states_path_2 = os.path.join(self.temp_dir.name, "rng_states_2.json")

        rng1 = RandomnessGeneratorStates()

        # Just consuming some randomness before creating the next one:
        torch.rand(10)
        np.random.rand(10)
        random.random()

        rng2 = RandomnessGeneratorStates()

        rng1.save(self.rng_states_path)
        rng2.save(rng_states_path_2)

        loaded_rng1 = RandomnessGeneratorStates.load(self.rng_states_path)
        loaded_rng2 = RandomnessGeneratorStates.load(rng_states_path_2)

        loaded_rng1.apply()
        torch_rand1 = torch.rand(1).item()
        np_rand1 = np.random.rand()
        py_rand1 = random.random()

        loaded_rng2.apply()
        torch_rand2 = torch.rand(1).item()
        np_rand2 = np.random.rand()
        py_rand2 = random.random()

        self.assertNotAlmostEqual(torch_rand1, torch_rand2, places=7)
        self.assertNotAlmostEqual(np_rand1, np_rand2, places=7)
        self.assertNotAlmostEqual(py_rand1, py_rand2, places=7)

    def test_random_state_tuple_structure(self):
        rng1 = RandomnessGeneratorStates()
        rng1.save(self.rng_states_path)

        rng2 = RandomnessGeneratorStates.load(self.rng_states_path)
        self.assertIsInstance(rng2.random_state, tuple)
        self.assertIsInstance(rng2.random_state[0], int)
        self.assertIsInstance(rng2.random_state[1], tuple)
        self.assertIsInstance(rng2.random_state[2], (type(None), float))

    def test_numpy_state_structure(self):
        rng1 = RandomnessGeneratorStates()
        rng1.save(self.rng_states_path)

        rng2 = RandomnessGeneratorStates.load(self.rng_states_path)
        self.assertIsInstance(rng2.numpy_state, tuple)
        self.assertIsInstance(rng2.numpy_state[0], str)
        self.assertIsInstance(rng2.numpy_state[1], np.ndarray)
        self.assertEqual(rng2.numpy_state[1].dtype, np.uint32)
        self.assertIsInstance(rng2.numpy_state[2], int)
        self.assertIsInstance(rng2.numpy_state[3], int)
        self.assertIsInstance(rng2.numpy_state[4], float)

    def test_reproducibility_across_runs(self):
        rng1 = RandomnessGeneratorStates()
        rng1.save(self.rng_states_path)

        random_numbers1 = [random.random() for _ in range(5)]
        torch_tensor1 = torch.rand(5).tolist()
        numpy_array1 = np.random.rand(5).tolist()

        # Simulate a different execution session:
        torch.manual_seed(123)
        np.random.seed(123)
        random.seed(123)

        rng2 = RandomnessGeneratorStates.load(self.rng_states_path)
        rng2.apply()

        random_numbers2 = [random.random() for _ in range(5)]
        torch_tensor2 = torch.rand(5).tolist()
        numpy_array2 = np.random.rand(5).tolist()

        self.assertEqual(random_numbers1, random_numbers2)
        self.assertEqual(torch_tensor1, torch_tensor2)
        self.assertEqual(numpy_array1, numpy_array2)


if __name__ == "__main__":
    unittest.main()
