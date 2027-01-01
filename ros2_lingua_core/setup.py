from pathlib import Path

from setuptools import find_packages, setup

# resolve(): colcon build --symlink-install runs this file through a symlink in
# the build folder, where there is no README.md
README = Path(__file__).resolve().parent / "README.md"

REPO = "https://github.com/purahan/ros2_lingua"

setup(
    name="ros2_lingua_core",
    version="0.2.0",
    description=(
        "Turn natural language instructions into checked plans of robot capabilities with an LLM"
    ),
    long_description=README.read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="ros2_lingua contributors",
    license="Apache-2.0",
    url=REPO,
    project_urls={
        "Documentation": "https://purahan.github.io/ros2_lingua/",
        "Source": REPO,
        "Issues": f"{REPO}/issues",
        "Changelog": f"{REPO}/blob/main/CHANGELOG.md",
    },
    keywords=["robotics", "llm", "planning", "natural language", "ros2"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.10",
    packages=find_packages(),
    package_data={"ros2_lingua_core.eval": ["cases.yaml"]},
    tests_require=["pytest"],
    extras_require={
        "openai": ["openai"],
        "anthropic": ["anthropic"],
        "ollama": ["ollama"],
        "all": ["openai", "anthropic", "ollama"],
        # python -m ros2_lingua_core.eval (the grounding evaluation)
        "eval": ["pyyaml"],
        "dev": [
            "pyyaml",
            "pytest>=7.0,<8.1.0",
            "pytest-cov>=4.0",
            "pytest-timeout>=2.0",
        ],
    },
    zip_safe=True,
)
