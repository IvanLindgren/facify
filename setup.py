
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
        "dlib-bin",
        "flask",
        "gunicorn"
    ],
    author="Denis Kornilov",
    author_email="denis.kornilov12@yandex.ru",
    description="A library to create Obamify-style face morphs.",
    python_requires='>=3.6',
)
