#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from hybnetic_interfaces.msg import MagneticInputs
from std_msgs.msg import Float64MultiArray
import math
from sensor_msgs.msg import JointState

class MagneticInputsPublisherNode(Node):
    def __init__(self):
        super().__init__("magnetic_inputs_publisher")
        self.start_time = self.get_clock().now()
        
        self.declare_parameter("timer_period", 0.01)
        self.velocities = 0.5 # Hz
        # Convert velocities to rad/sec
        self.velocities = self.velocities * 2 * math.pi

        #self.declare_parameter("init_angles", 2)
        #self.declare_parameter("velocities", 2)

        #self.timer_period_ = self.get_parameter("timer_period").value

        self.init_magnet_angles = [0, 0, math.pi, math.pi]
        #self.init_current = 0

        self.simulated_joint_states_subscriber_ = self.create_subscription(JointState, "/joint_states", self.publish_inputs, 1)
        self.magnetic_inputs_publisher_ = self.create_publisher(MagneticInputs, "/hybnetic/magnetic_inputs_test", 1)
        self.magnet_joint_publisher_ = self.create_publisher(Float64MultiArray, "/arm_controller/commands", 1)
        #self.number_timer_ = self.create_timer(self.timer_period_, self.publish_magnetic_inputs)

    def publish_inputs(self, joint_state_msg: JointState):
        msg = MagneticInputs()

        # Get current ROS time
        t = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9  # seconds

        #msg.magnet_angles = joint_state_msg.position[-4:]
        # Create dictionary from joint_states so that we always get the right joints
        joint_states_dict = {}
        for i in range(len(joint_state_msg.position)):
            joint_states_dict[joint_state_msg.name[i]] = joint_state_msg.position[i]
        
        msg.magnet_angles = [joint_states_dict['magnet_1_joint'], joint_states_dict['magnet_2_joint'], joint_states_dict['magnet_3_joint'], joint_states_dict['magnet_4_joint']]

        # msg.magnet_angles = [
        #     self.init_magnet_angles[i] + self.velocities * t
        #     for i in range(len(self.init_magnet_angles))
        # ]
        msg.coil_current = 20*math.sin(t)

        # joint_commands_msg = Float64MultiArray()
        # joint_commands_msg.data = [0, 0, 0, 0, 0, 0, 0, self.init_magnet_angles[0] + self.velocities * t, self.init_magnet_angles[1] + self.velocities * t, self.init_magnet_angles[2] + self.velocities * t, self.init_magnet_angles[3] + self.velocities * t, self.init_magnet_angles[0] + self.velocities * t, self.init_magnet_angles[1] + self.velocities * t, self.init_magnet_angles[2] + self.velocities * t, self.init_magnet_angles[3] + self.velocities * t]
        
        self.magnetic_inputs_publisher_.publish(msg)
        #self.magnet_joint_publisher_.publish(joint_commands_msg)
        #self.get_logger().info(str(list(msg.magnet_angles)))

    
    

def main(args=None):
    rclpy.init(args=args)
    node = MagneticInputsPublisherNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
