
from setuptools import setup, find_packages

setup(
    name="facify",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "scipy",
        "imageio",
        "opencv-python-headless",
        "dlib",
        "flask",
        "gunicorn"
    ],
    author="Your Name",
    description="A library to create Obamify-style face morphs.",
    python_requires='>=3.6',
)
