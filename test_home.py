# conda activate /home/etu-admin/Desktop/Flavia/internship/cyu_tut
import time
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper

ROBOT_PORT = "/dev/ttyACM0"
ROBOT_ID   = "kappa"

def main():
    config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID)
    robot  = SO101NoGripper(config)
    robot.connect()
    
    print("\n--- POSIZIONE FISICA ATTUALE DEI MOTORI ---")
    obs = robot.get_observation()
    for key, val in obs.items():
        print(f"{key}: {val:.2f}°")
    
    robot.disconnect()

if __name__ == "__main__":
    main()