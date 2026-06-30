from lerobot.robots.so_follower.so_follower import SOFollower

class SO101NoGripper(SOFollower):
    """
    wrapper for lerobot SO-101 follower
    removes gripper motor - ID 6 from std config
    """
    
    def __init__(self, config):
        super().__init__(config)

        bus = self.bus

        # removing motor from main dict
        if "gripper" in bus.motors:
            del bus.motors["gripper"]

        # invalidating cached_property computed by self.motors
        for cached_name in ("ids", "models", "_has_different_ctrl_tables"):
            bus.__dict__.pop(cached_name, None)

        # removing gripper motor from calibration data
        if "gripper" in self.calibration:
            del self.calibration["gripper"]