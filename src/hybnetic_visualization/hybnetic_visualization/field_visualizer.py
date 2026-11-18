#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from hybnetic_interfaces.msg import MagneticInputs
from geometry_msgs.msg import Point
from geometry_msgs.msg import Vector3
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener


class FieldVisualizerNode(Node):
    def __init__(self):
        super().__init__("field_visualizer")

        #self.declare_parameter('use_sim_time', True)

        self.field_position = Point(x=0.0, y=0.0, z=0.0)

        self.field_position_subscriber_ = self.create_subscription(Point, "/hybnetic/field_position", self.callback_update_field_position, 1)
        self.field_vector_subscriber_ = self.create_subscription(Vector3, "/hybnetic/desired_field_vector", self.callback_publish_desired_field_vector_marker, 1)
        self.field_vector_subscriber_ = self.create_subscription(Vector3, "/hybnetic/actual_field_vector", self.callback_publish_actual_field_vector_marker, 1)
        self.create_subscription(Vector3, "/hybnetic/achieved_force", self.callback_publish_force_marker, 1)
        self.desired_field_vector_marker_publisher_ = self.create_publisher(Marker, "/hybnetic/visualization/desired_field_vector_marker", 1)
        self.actual_field_vector_marker_publisher_ = self.create_publisher(Marker, "/hybnetic/visualization/actual_field_vector_marker", 1)
        self.force_marker_publisher_ = self.create_publisher(Marker, "/hybnetic/visualization/force_vector_marker", 1)

        # TF buffer and listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.source_frame = 'rego_link'
        self.target_frame = 'base_link'  # RViz fixed frame


    def callback_update_field_position(self, msg: Point):
        # self.get_logger().info(msg.data)
        self.field_position = msg

    def callback_publish_desired_field_vector_marker(self, msg: Vector3):

        # Start and end points of arrow
        start_point = self.field_position
        end_point = Point(x=self.field_position.x+msg.x*10, y=self.field_position.y+msg.y*10, z=self.field_position.z+msg.z*10)

        
        field_vector_marker = Marker()
        field_vector_marker.header.frame_id = "workspace_center"
        field_vector_marker.header.stamp = Time().to_msg()
        #field_vector_marker.ns = "vector_arrow"
        field_vector_marker.id = 0
        field_vector_marker.type = Marker.ARROW
        field_vector_marker.action = Marker.ADD


        field_vector_marker.points = [start_point, end_point]


        # Arrow thickness (shaft diameter, head diameter, head length)
        field_vector_marker.scale.x = 0.02  # shaft diameter
        field_vector_marker.scale.y = 0.04  # head diameter
        field_vector_marker.scale.z = 0.05  # head length

        # Color (RGBA)
        field_vector_marker.color.r = 1.0
        field_vector_marker.color.g = 0.0
        field_vector_marker.color.b = 0.0
        field_vector_marker.color.a = 0.5

        # 0.5s lifetime: arrow disappears if no new message arrives within
        # that window — so it vanishes automatically when switching to manual
        field_vector_marker.lifetime = Duration(seconds=0.5).to_msg()
        self.desired_field_vector_marker_publisher_.publish(field_vector_marker)


    def callback_publish_actual_field_vector_marker(self, msg: Vector3):

        # Start and end points of arrow
        start_point = self.field_position
        end_point = Point(x=self.field_position.x+msg.x*10, y=self.field_position.y+msg.y*10, z=self.field_position.z+msg.z*10)

        
        field_vector_marker = Marker()
        field_vector_marker.header.frame_id = "workspace_center"
        field_vector_marker.header.stamp = Time().to_msg()
        #field_vector_marker.ns = "vector_arrow"
        field_vector_marker.id = 0
        field_vector_marker.type = Marker.ARROW
        field_vector_marker.action = Marker.ADD


        field_vector_marker.points = [start_point, end_point]


        # Arrow thickness (shaft diameter, head diameter, head length)
        field_vector_marker.scale.x = 0.02  # shaft diameter
        field_vector_marker.scale.y = 0.04  # head diameter
        field_vector_marker.scale.z = 0.05  # head length

        # Color (RGBA)
        field_vector_marker.color.r = 0.0
        field_vector_marker.color.g = 0.0
        field_vector_marker.color.b = 1.0
        field_vector_marker.color.a = 1.0

        field_vector_marker.lifetime.sec = 0  # persists until overwritten
        self.actual_field_vector_marker_publisher_.publish(field_vector_marker)



    def callback_publish_force_marker(self, msg: Vector3):
        scale = 50.0  # m/N display scale — increase if force is tiny, decrease if too large
        start = self.field_position
        end = Point(x=start.x + msg.x * scale,
                    y=start.y + msg.y * scale,
                    z=start.z + msg.z * scale)

        marker = Marker()
        marker.header.frame_id = "workspace_center"
        marker.header.stamp = Time().to_msg()
        marker.id = 2
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.points = [start, end]
        marker.scale.x = 0.005   # shaft diameter
        marker.scale.y = 0.010   # head diameter
        marker.scale.z = 0.015   # head length
        marker.color.r = 0.0
        marker.color.g = 0.8
        marker.color.b = 0.0
        marker.color.a = 1.0
        marker.lifetime = Duration(seconds=1.0).to_msg()
        self.force_marker_publisher_.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = FieldVisualizerNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
