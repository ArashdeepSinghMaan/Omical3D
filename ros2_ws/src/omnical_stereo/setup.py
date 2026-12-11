from setuptools import setup

setup(
    name="omnical_stereo",
    version="0.1.0",
    packages=["omnical_stereo"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/omnical_stereo"]), ("share/omnical_stereo", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["stereo_node = omnical_stereo.stereo_node:main"]},
)
