# computer-vision
This is a guide for setting up the computer vision with the Intel Realsense D435 Camera and YOLOv8 algorithm. Hardware is specified in the thesis.

This project uses Khadas VIM4, and a ubuntu computer.
It should also work on other microprocessors, as long as they have Ubuntu 24.04.

## Preliminary steps
Steps to set up the system before importing from tht Github.

### Flashing the Khadas VIM4
- Download the [OS image](https://dl.khadas.com/products/vim4/firmware/ubuntu/) , "vim4-ubuntu-24.04-server-linux-5.15-fenix-1.7.3-241129-emmc.img.xz"
- Flash the VIM4 using the [official khadas guide](https://docs.khadas.com/products/sbc/vim4/install-os/install-os-into-emmc-via-usb-tool)

### Setting up SSH
Easiest way to program a microprocessor(MP) is to set up a ssh (secure shell).

- (Optional step but makes things much easier later on):
On your computer download visual studio code. In vscode, download the extensions named "Remote - SSH" from Microsoft.
This will add a new menu on the left called "Remote explorer".

The MP and your computer have to be on the same wifi. If you have a wifi that allows communication between devices locally, no worries. If not there are two options:
1. Use mobile hotspot from your smartphone
2. Most laptops have an option to "share" their wifi as a router would. Which makes it possible to connect SSH using eduroam or similar networks. (recommended method)

Connect a keyboard to the MP and connect it to a screen.

Check for available WiFi:
```
nmcli d wifi list
```

If your wifi does not show up, worry not, it takes some time.
Connect to a wifi:
```
nmcli d wifi connect "<ssid>" password "<password>"
```

If you want to double check if there is a connection write:
```
nmcli c
```

This should give you all previous connections, and the wifi currently connected should be green.
Check if SSH is activated on the MP:

```
sudo systemctl status ssh
```

If it is not enabled write:
```
sudo systemctl start ssh
sudo systemctl enable ssh
```
And check again.

Finally check the MPs ip adress:
```
ip a
```

The ip adress is the one under "wlan0" next to "inet".

Make sure your computer is connected to the same wifi as the MP (not necesarry if hotspot from laptopt).
In vscode open the extensions-tab and press the pluss sign next to "SSH". This should open the text-box at the top of the screen.
Write:

```
ssh <name>@<ip>
```

Where "name" is whatever is written before "@" on the MP. (on Khadas VIM3/4 it is khadas@Khadas, meaning "name" is khadas).
"ip" is the ip-adress found on the MP.

Writing in the terminal in vscode, will now be the same as writing directly on the MP.

## Importing this directory to your MP
To import this directory to the MP simply go to the file location wherever you want it to appear and write:
```
sudo git clone http://turlab.itk.ntnu.no/turlab/sensing-rig/computer-vision.git
```
## Install ROS2 Jazzy
Follow the [ROS2 installation guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
Or just use this:

Enable required repositories
```
locale  # check for UTF-8

sudo apt update && sudo apt install locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

locale  # verify settings
```
Enable required repositories
```
sudo apt install software-properties-common
sudo add-apt-repository universe
```
```
sudo apt update && sudo apt install curl -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
```
```
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
```
Install
```
sudo apt update
sudo apt upgrade
```
```
sudo apt install ros-jazzy-desktop
```
Source the environment
```
# Replace ".bash" with your shell if you're not using bash
# Possible values are: setup.bash, setup.sh, setup.zsh
source /opt/ros/jazzy/setup.bash
```
You will also need this when workin with ROS2
```
sudo apt install python3-colcon-common-extensions
```
Now your ROS2 is installed and should work!

## Downloading nessecary packages and libraries

### Python 3.9
This project requires Python version 3.9 for the following library:
- pyrealsens2 
(currently not supported for python 3.12 as of june 2025)

We need to install python 3.9 to run the cv_algorithm, while still the systemwide Khadas VIM4 runs on 3.12:
```
sudo apt update
sudo apt upgrade -y
```
```
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
```
```
sudo apt install -y python3.9 python3.9-dev python3.9-distutils
```
```
curl -sS https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python3.9 get-pip.py --user
```
Verify installation
```
python3.9 --version
python3.9 -m pip --version
```
### opencv
```
python3.9 -m pip install opencv-python
```
### Install numpy for python 3.9
```
python3.9 -m pip install --user numpy

```
### Install ultralytics for python 3.9
```
python3.9 -m pip install --user ultralytics
```
```
python3.9 -m pip install --user opencv-python torch torchvision matplotlib pillow numpy
```
### Install pyrealsense2 for python 3.9
```
python3.9 -m pip install --user pyrealsense2==2.55.1.6486
```

## Launch the YOLO script
In one terminal run this:
```
source /opt/ros/jazzy/setup.bash
python3.9 ~/computer-vision/src/cv_algorithm/scripts/fish_yolo.py
```

## Launch the ROS2 publisher node 
In a second terminal run this:
```
source /opt/ros/jazzy/setup.bash
ros2 run cv_algorithm fish_publisher
```
If this does not work, try
```
cd ~/computer-vision/src/cv_algorithm
source ~/computer-vision/install/setup.bash
ros2 run cv_algorithm fish_publisher
```

## Launch fish_yolo_test_restore:

Works as fish_yolo, but needs restore_roi, so it should be ran from computer_vision/src as amodule

```
source /opt/ros/jazzy/setup.bash
cd ~/computer-vision/src
python3.9 -m cv_algorithm.scripts.fish_yolo_test_restore -v

```

## Simple data collection
```
python3.9 ~/computer-vision/src/cv_algorithm/tools/simple_data_collection.py

```

## Tracking 

yolo_tracker.py needs to be imported to tools
Some configurations can be done on stationary computer before, such as choosing to save timing data, and choosing to save both annotated and non annotated frames

Run as this:
```
cd ~/computer-vision/src
python3.9 -m cv_algorithm.test.test_tracking -v

```


