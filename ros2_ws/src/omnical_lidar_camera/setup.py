from setuptools import setup

setup(
    name="omnical_lidar_camera",
    version="0.1.0",
    packages=["omnical_lidar_camera"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/omnical_lidar_camera"]), ("share/omnical_lidar_camera", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["extrinsics_node = omnical_lidar_camera.extrinsics_node:main"]},
)
