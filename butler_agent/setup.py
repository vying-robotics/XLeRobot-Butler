from glob import glob

from setuptools import find_packages, setup

package_name = "butler_agent"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Vincent Ying",
    maintainer_email="vincent@vincenty.ing",
    description="Agentic layer: language-model planner over the robot's skills as tools, mock world for evaluation",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "planner = butler_agent.planner:main",
            "evaluate = butler_agent.evaluate:main",
            "voice_session = butler_agent.voice_session:main",
            "converse = butler_agent.conversation:main",
        ],
    },
)
