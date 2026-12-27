"""DriveTTO Navtest PDMS benchmark with maximin control ranking."""

from navsim.common.dataclasses import Trajectory
from .agent import DriveTTOPolicyAgent


class DriveTTONavtestPDMSAgent(DriveTTOPolicyAgent):
    def compute_trajectory(self, agent_input):
        outputs, self.last_diagnostic = self.predict_all(agent_input, policies=("maximin_control",))
        return Trajectory(poses=outputs["maximin_control"])
