#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Packaging metadata for the synthetic-data ladder optimization MVP."""

from setuptools import setup, find_packages

# 
# 这个文件用于声明项目打包信息，包括版本号、源码目录和安装要求。

with open('README.md', 'r', encoding='utf-8') as f:
    # 读取 README 作为包的长描述。
    long_description = f.read()

# setup(...) 用来注册项目的元数据与打包规则。
setup(
    name='bitrate-ladder-rl',
    version='0.2.0',
    author='Bitrate Ladder RL Research Team',
    description='Synthetic-data MVP for deep reinforcement learning based bitrate ladder optimization',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/bitrate-ladder-rl',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[],
    python_requires='>=3.9',
)
