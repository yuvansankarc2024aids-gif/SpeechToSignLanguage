from setuptools import setup, find_packages

with open("requirements.txt", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="sign-speech-translator",
    version="1.0.0",
    description="Bidirectional Sign Language to Speech and Speech to Sign Language translator",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Sign-Speech Translator Contributors",
    license="MIT",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=requirements,
    python_requires=">=3.9",
    entry_points={
        "console_scripts": [
            "sign-speech-translator=sign_speech_translator.main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
    ],
)
