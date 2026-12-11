from setuptools import setup

setup(
    name="omnical_camera",
    version="0.1.0",
    packages=["omnical_camera"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/omnical_camera"]), ("share/omnical_camera", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["calibration_node = omnical_camera.calibration_node:main"]},
)
