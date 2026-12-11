from setuptools import setup

setup(
    name="omnical_hand_eye",
    version="0.1.0",
    packages=["omnical_hand_eye"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/omnical_hand_eye"]), ("share/omnical_hand_eye", ["package.xml"])],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["hand_eye_node = omnical_hand_eye.hand_eye_node:main"]},
)
