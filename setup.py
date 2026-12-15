import os
import re
import subprocess

# To use a consistent encoding
from codecs import open as copen

from setuptools import find_packages, setup
from setuptools.command.install import install
from subprocess import call

here = os.path.abspath(os.path.dirname(__file__))

# Get the long description from the relevant file
with copen(os.path.join(here, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()


def read(*parts):
    with copen(os.path.join(here, *parts), 'r') as fp:
        return fp.read()


def find_version(*file_paths):
    version_file = read(*file_paths)
    version_match = re.search(r"^__version__ = ['\"]([^'\"]*)['\"]",
                              version_file, re.M)
    if version_match:
        return version_match.group(1)
    raise RuntimeError("Unable to find version string.")


__version__ = find_version("LISA", "__version__.py")

test_deps =[
    "pytest",
    "pytest-cov",
]

extras = {
    'test': test_deps,
}


setup(
    name='LISA',
    version=__version__,
    python_requires='>3.10.0',
    description="Library for Indoor Semantic Adaptation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/SIMNAV-Project/LISA",
    author="Michele Antonazzi",
    author_email="micheleantonazzi@gmail.com",
    # Choose your license
    license='Apache License 2.0',
    include_package_data=True,
    classifiers=[
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3'
    ],
    packages=find_packages(exclude=['contrib', 'docs', 'tests*', 'scripts', 'scripts.*']),
    tests_require=test_deps,
    # Add here the package dependencies
    install_requires=[
        'torch',
        'scipy',
        'ftfy',
        'opencv-python',
        'setuptools',
        'pillow',
        'imageio',
        'timm',
        'regex',
        'transformers==4.57.3',
        'einops',
        'peft',
        'moviepy',
        'detectron2 @ git+https://github.com/facebookresearch/detectron2.git'
    ],
    entry_points={
        'console_scripts': [
        ],
    },
    test_deps=test_deps,
    extras_require=extras,
)