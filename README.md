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
sudo apt install -y python3.9 python3.9-dev python3.9-distutils
```
```
curl -sS https://bootstrap.pypa.io/get-pip.py | sudo python3.9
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
python3.9 -m pip install --upgrade --force-reinstall --user numpy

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










## Getting started

To make it easy for you to get started with GitLab, here's a list of recommended next steps.

Already a pro? Just edit this README.md and make it your own. Want to make it easy? [Use the template at the bottom](#editing-this-readme)!

## Add your files

- [ ] [Create](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#create-a-file) or [upload](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#upload-a-file) files
- [ ] [Add files using the command line](https://docs.gitlab.com/topics/git/add_files/#add-files-to-a-git-repository) or push an existing Git repository with the following command:

```
cd existing_repo
git remote add origin http://turlab.itk.ntnu.no/turlab/sensing-rig/computer-vision.git
git branch -M main
git push -uf origin main
```

## Integrate with your tools

- [ ] [Set up project integrations](http://turlab.itk.ntnu.no/turlab/sensing-rig/computer-vision/-/settings/integrations)

## Collaborate with your team

- [ ] [Invite team members and collaborators](https://docs.gitlab.com/ee/user/project/members/)
- [ ] [Create a new merge request](https://docs.gitlab.com/ee/user/project/merge_requests/creating_merge_requests.html)
- [ ] [Automatically close issues from merge requests](https://docs.gitlab.com/ee/user/project/issues/managing_issues.html#closing-issues-automatically)
- [ ] [Enable merge request approvals](https://docs.gitlab.com/ee/user/project/merge_requests/approvals/)
- [ ] [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## Test and Deploy

Use the built-in continuous integration in GitLab.

- [ ] [Get started with GitLab CI/CD](https://docs.gitlab.com/ee/ci/quick_start/)
- [ ] [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/ee/user/application_security/sast/)
- [ ] [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/ee/topics/autodevops/requirements.html)
- [ ] [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/ee/user/clusters/agent/)
- [ ] [Set up protected environments](https://docs.gitlab.com/ee/ci/environments/protected_environments.html)

***

# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thanks to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README

Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Name
Choose a self-explaining name for your project.

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
