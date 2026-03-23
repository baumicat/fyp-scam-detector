import os
import wave
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

from predict import get_text_score, get_image_score, get_audio_score, get_video_score
from main import analyze_content

try:
    import cv2
except ImportError:
    cv2 = None


class TestScoreFunction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix="fyp_tests_")

        cls.image_path = os.path.join(cls.test_dir, "test_image.jpg")
        dummy_img = Image.new("RGB", (224, 224), color="red")
        dummy_img.save(cls.image_path)

        # Create dummy WAV (16kHz, 1 sec)
        cls.audio_path = os.path.join(cls.test_dir, "test_audio.wav")
        sample_rate = 16000
        duration_sec = 1
        n_samples = sample_rate * duration_sec
        audio = (np.random.uniform(-0.3, 0.3, n_samples) * 32767).astype(np.int16)

        with wave.open(cls.audio_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio.tobytes())

        # Create dummy video 
        cls.video_path = os.path.join(cls.test_dir, "test_video.mp4")
        if cv2 is not None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(cls.video_path, fourcc, 8.0, (224, 224))
            for _ in range(16):
                frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                writer.write(frame)
            writer.release()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def test_text_score(self):
        text = "Buy cheap products now! Click here for amazing deals!"
        score = get_text_score(text)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        print(f"Text score: {score:.4f}")

    def test_image_score_with_dummy_image(self):
        score = get_image_score(self.image_path)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        print(f"Image score: {score:.4f}")

    def test_audio_score_with_dummy_audio(self):
        score = get_audio_score(self.audio_path)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        print(f"Audio score: {score:.4f}")

    def test_video_score_with_dummy_video(self):
        if cv2 is None:
            self.skipTest("cv2 not installed; skipping video test")
        if not os.path.exists(self.video_path):
            self.skipTest("Dummy video not created; skipping video test")

        score = get_video_score(self.video_path)
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        print(f"Video score: {score:.4f}")

    def test_multimodal_partial_input_text_only(self):
        result = analyze_content(text="Urgent! Verify your account now.")
        self.assertIn("scam_likelihood", result)
        self.assertIn("classification", result)
        self.assertIn("confidence", result)
        self.assertTrue(0.0 <= result["scam_likelihood"] <= 1.0)
        self.assertTrue(0.0 <= result["confidence"] <= 1.0)
        print(f"Text-only result: {result}")

    def test_multimodal_partial_input_text_image(self):
        result = analyze_content(
            text="Limited offer. Send payment immediately.",
            image_path=self.image_path
        )
        self.assertIn("scam_likelihood", result)
        self.assertIn("classification", result)
        self.assertIn("confidence", result)
        self.assertTrue(0.0 <= result["scam_likelihood"] <= 1.0)
        self.assertTrue(0.0 <= result["confidence"] <= 1.0)
        print(f"Text+Image result: {result}")

    def test_score_ranges(self):
        text = "Test scam message"
        text_score = get_text_score(text)
        self.assertTrue(0 <= text_score <= 1, f"Text score {text_score} out of range")
        print("All scores in valid range")


if __name__ == "__main__":
    unittest.main()