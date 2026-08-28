import json
import unittest
from unittest.mock import MagicMock, call, patch

import requests
from gguf.utility import SafetensorRemote


class TestSafetensorRemote(unittest.TestCase):
    def test_range_read_retries_rate_limit_using_retry_after(self) -> None:
        throttled = MagicMock()
        throttled.status_code = 429
        throttled.headers = {"Retry-After": "17"}

        success = MagicMock()
        success.status_code = 206
        success.headers = {}
        success.content = b"data-extra"

        with (
            patch("requests.get", side_effect=[throttled, success]) as get,
            patch("gguf.utility.time.sleep") as sleep,
        ):
            self.assertEqual(
                SafetensorRemote.get_data_by_range(
                    "https://example.com/model.safetensors", 10, 4
                ),
                b"data",
            )

        self.assertEqual(get.call_count, 2)
        self.assertEqual(
            get.call_args_list[0].kwargs["headers"]["Range"], "bytes=10-14"
        )
        self.assertEqual(get.call_args_list[0].kwargs["timeout"], (30, 180))
        sleep.assert_called_once_with(17.0)
        throttled.close.assert_called_once_with()
        success.close.assert_called_once_with()

    def test_range_read_retries_transport_errors_with_bounded_backoff(self) -> None:
        success = MagicMock()
        success.status_code = 206
        success.headers = {}
        success.content = b"ok"

        with (
            patch(
                "requests.get",
                side_effect=[
                    requests.ConnectionError("reset"),
                    requests.Timeout(),
                    success,
                ],
            ),
            patch("gguf.utility.time.sleep") as sleep,
        ):
            self.assertEqual(
                SafetensorRemote.get_data_by_range(
                    "https://example.com/model.safetensors", 0
                ),
                b"ok",
            )

        self.assertEqual(sleep.call_args_list, [call(5.0), call(10.0)])

    def test_range_read_retry_delay_is_capped(self) -> None:
        self.assertEqual(SafetensorRemote._request_retry_delay(8), 60.0)
        self.assertEqual(SafetensorRemote._request_retry_delay(1, "300"), 60.0)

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
                SafetensorRemote.get_list_tensors_hf_model("example/model", revision),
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
                SafetensorRemote.get_list_tensors_hf_model("example/model", "abc123"),
                {},
            )

        read.assert_called_once_with(index_url, 0)
        tensors.assert_called_once_with(shard_url)


if __name__ == "__main__":
    unittest.main()
