# Neuromorphic Motion Segmentation

## Overview

This project investigates bio-inspired motion segmentation using an event-based camera mounted on a mobile robotic platform.

Unlike conventional cameras, event-based cameras asynchronously detect changes in pixel brightness rather than capturing full images at a fixed frame rate.

When the camera moves (on a robot), stationary objects generate apparent motion in the event stream. Independently moving objects also generate events, making motion segmentation a challenging task.

## Objectives

The main objectives are:

-Study motion segmentation using bio-inspired Object Motion
 Sensitivity (OMS) mechanisms.
-Analyze segmentation failures under translational and rotational 
 camera motion.
-Investigate the influence of object depth.
-Explore the contribution of IMU and odometry information to improve
motion segmentation.

## Technical Environment

-Operating System: Ubuntu 22.04
-Programming Language: Python
-Robotics Middleware: ROS 2
-Event-based Camera: DAVIS346
-Version Control: Git / GitHub

## Project Structure

-'docs/': Scientific documentation and experiments.
-'notebooks/': Data exploration and visualization.
-'Src/': Main Python implementation.
-'tests/': Automated tests.
-'configs/': Experiment configurations.
-'scripts/': Execution scripts.
-'data/': Input datasets.
-'results/': Experimental results.

## Project Status

Currently setting up the development environment and studying event-based vision and motion segmentation.
