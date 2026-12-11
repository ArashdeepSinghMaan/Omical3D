from setuptools import setup

setup(
    name="omnical_pose_estimation",
    version="0.1.0",
    packages=["omnical_pose_estimation"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/omnical_pose_estimation"]), ("share/omnical_pose_estimation", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["pose_node = omnical_pose_estimation.pose_node:main"]},
)
