import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from threading import Event

from bio_scanner.app.response_cache import cached


class ResponseCacheTests(unittest.TestCase):
    def test_image_parameters_and_cancellation(self):
        calls=[]
        @cached('test')
        def run(data, crop=None, cancelled=None):
            calls.append(crop)
            return {'score':len(calls),'crop':crop}
        with TemporaryDirectory() as root, patch.dict(os.environ,{'BIO_SCANNER_CACHE_DIR':root}):
            first=run(io.BytesIO(b'original'),crop='a')
            self.assertEqual(run(io.BytesIO(b'original'),crop='a'),first)
            self.assertEqual(len(calls),1)
            self.assertNotEqual(run(io.BytesIO(b'original'),crop='b'),first)
            self.assertNotEqual(run(io.BytesIO(b'different'),crop='a'),first)
            cancelled=Event();cancelled.set()
            run(io.BytesIO(b'cancelled'),cancelled=cancelled)
            run(io.BytesIO(b'cancelled'),cancelled=cancelled)
            self.assertEqual(len(calls),5)


if __name__=='__main__':unittest.main()
