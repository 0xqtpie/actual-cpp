import json
import unittest
from unittest.mock import patch

from gguf.utility import SafetensorRemote


class TestSafetensorRemote(unittest.TestCase):
    def test_single_file_uses_pinned_revision(self) -> None:
        revision = "refs/pr/42"
        expected = (
            "https://huggingface.co/example/model/resolve/"
            "refs%2Fpr%2F42/model.safetensors"
        )

        with (
            patch.object(
                SafetensorRemote, "check_file_exist", return_value=True
            ) as exists,
            patch.object(
                SafetensorRemote, "get_list_tensors", return_value={}
            ) as tensors,
        ):
            self.assertEqual(
                SafetensorRemote.get_list_tensors_hf_model(
                    "example/model", revision
                ),
                {},
            )

        exists.assert_called_once_with(expected)
        tensors.assert_called_once_with(expected)

    def test_sharded_model_uses_pinned_revision(self) -> None:
        index_url = (
            "https://huggingface.co/example/model/resolve/"
            "abc123/model.safetensors.index.json"
        )
        shard_url = (
            "https://huggingface.co/example/model/resolve/"
            "abc123/model-00001-of-00001.safetensors"
        )
        index = json.dumps(
            {"weight_map": {"model.weight": "model-00001-of-00001.safetensors"}}
        ).encode()

        with (
            patch.object(
                SafetensorRemote, "check_file_exist", side_effect=[False, True]
            ),
            patch.object(
                SafetensorRemote, "get_data_by_range", return_value=index
            ) as read,
            patch.object(
                SafetensorRemote, "get_list_tensors", return_value={}
            ) as tensors,
        ):
            self.assertEqual(
                SafetensorRemote.get_list_tensors_hf_model(
                    "example/model", "abc123"
                ),
                {},
            )

        read.assert_called_once_with(index_url, 0)
        tensors.assert_called_once_with(shard_url)


if __name__ == "__main__":
    unittest.main()
