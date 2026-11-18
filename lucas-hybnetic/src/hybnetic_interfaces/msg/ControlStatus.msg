string mode                          # 'off' | 'field' | 'force' | 'rotating' | 'tip_control'
bool   active
string status_text
string sub_state                     # rotating: align/live/rotate; tip: orientation/torque/failed
geometry_msgs/Vector3 achieved_field
geometry_msgs/Vector3 achieved_force
float64 cost
float64[4] magnet_angles             # last commanded
float64 coil_current                 # last commanded
