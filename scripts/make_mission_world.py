"""Generate the multi-vehicle moving-mission world (PX4 Gazebo Harmonic / SDF 1.9).

Scenario: 5 ground vehicles on a 3-lane road (all drive east +x at a common speed):
  carrier_a  : blue  AGV, flat take-off deck, carries the child UAV initially
  target_b   : white AGV with a red-H landing pad on its roof (YOLO/KCF target)
  car_c,-d,-e: green / yellow / purple distractor vehicles (no red-H pad)
Roof-top height is identical (0.44 m) for all vehicles so PX4's relative altitude
at take-off equals its relative altitude at touchdown on target_b.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "worlds" / "traffic_mission.sdf"


def mat(a, d, e=None, spec=(0.12, 0.12, 0.12)):
    e = e or (0.0, 0.0, 0.0)
    return (f"<material><ambient>{a[0]:.3f} {a[1]:.3f} {a[2]:.3f} 1</ambient>"
            f"<diffuse>{d[0]:.3f} {d[1]:.3f} {d[2]:.3f} 1</diffuse>"
            f"<emissive>{e[0]:.3f} {e[1]:.3f} {e[2]:.3f} 1</emissive>"
            f"<specular>{spec[0]} {spec[1]} {spec[2]} 1</specular></material>")


def vehicle_sdf(name, x, y, body_colors, roof_colors, target_pad=False, carrier=False):
    ambient, diffuse, emissive = body_colors
    r_amb, r_diff, r_emi = roof_colors
    parts = []
    parts.append(f'''    <model name="{name}">
      <pose>{x} {y} 0 0 0 0</pose>
      <self_collide>false</self_collide>
      <link name="base_link">
        <gravity>false</gravity>
        <inertial><mass>2000</mass><inertia><ixx>900</ixx><ixy>0</ixy><ixz>0</ixz><iyy>900</iyy><iyz>0</iyz><izz>1200</izz></inertia></inertial>
        <!-- Chassis -->
        <collision name="chassis_collision"><pose>0 0 0.27 0 0 0</pose><geometry><box><size>2.0 1.4 0.26</size></box></geometry>
          <surface><friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction></surface></collision>
        <visual name="chassis_visual"><pose>0 0 0.27 0 0 0</pose><geometry><box><size>2.0 1.4 0.26</size></box></geometry>
          {mat(ambient, diffuse, emissive)}</visual>
        <!-- Front / rear windshield-like dark stripes for readability from above -->
        <visual name="front_hood_stripe"><pose>0.80 0 0.405 0 0 0</pose><geometry><box><size>0.22 1.30 0.011</size></box></geometry>
          {mat((0.25,0.25,0.27),(0.42,0.43,0.46),(0,0,0))}</visual>
        <!-- Roof deck: collision top is z=0.44 for every vehicle -->
        <collision name="roof_collision"><pose>0 0 0.42 0 0 0</pose><geometry><box><size>1.55 1.55 0.04</size></box></geometry>
          <surface><friction><ode><mu>1.15</mu><mu2>1.15</mu2></ode></friction><bounce><restitution_coefficient>0.0</restitution_coefficient></bounce></surface></collision>
        <visual name="roof_visual"><pose>0 0 0.42 0 0 0</pose><geometry><box><size>1.55 1.55 0.04</size></box></geometry>
          {mat(r_amb, r_diff, r_emi)}</visual>
''')
    # wheels (visual only)
    for wx in (-0.68, 0.68):
        for wy in (-0.79, 0.79):
            parts.append(f'''        <visual name="wheel_{'f' if wx>0 else 'r'}{'l' if wy<0 else 'r'}"><pose>{wx} {wy} 0.14 1.5708 0 0</pose>
          <geometry><cylinder><radius>0.14</radius><length>0.15</length></cylinder></geometry>
          {mat((0.015,0.015,0.018),(0.035,0.035,0.04),(0,0,0),(0.02,0.02,0.02))}</visual>
''')
    if target_pad:
        # Red square landing pad with white ring + H, same design as YOLO training data.
        parts.append(f'''        <visual name="pad_red_base"><pose>0 0 0.430 0 0 0</pose><cast_shadows>false</cast_shadows>
          <geometry><box><size>1.4 1.4 0.020</size></box></geometry>
          {mat((0.70,0.035,0.02),(0.92,0.06,0.03),(0.10,0.005,0.0))}</visual>
        <visual name="pad_white_ring"><pose>0 0 0.4415 0 0 0</pose><cast_shadows>false</cast_shadows>
          <geometry><cylinder><radius>0.60</radius><length>0.003</length></cylinder></geometry>
          {mat((0.80,0.80,0.80),(0.97,0.97,0.97),(0.12,0.12,0.12))}</visual>
        <visual name="pad_red_inner"><pose>0 0 0.4445 0 0 0</pose><cast_shadows>false</cast_shadows>
          <geometry><cylinder><radius>0.47</radius><length>0.003</length></cylinder></geometry>
          {mat((0.70,0.035,0.02),(0.92,0.06,0.03),(0.10,0.005,0.0))}</visual>
        <visual name="pad_h_left"><pose>-0.20 0 0.4475 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.12 0.44 0.003</size></box></geometry>
          {mat((0.85,0.85,0.85),(0.98,0.98,0.98),(0.15,0.15,0.15))}</visual>
        <visual name="pad_h_right"><pose>0.20 0 0.4475 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.12 0.44 0.003</size></box></geometry>
          {mat((0.85,0.85,0.85),(0.98,0.98,0.98),(0.16,0.16,0.16))}</visual>
        <visual name="pad_h_mid"><pose>0 0 0.4475 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.40 0.12 0.003</size></box></geometry>
          {mat((0.85,0.85,0.85),(0.98,0.98,0.98),(0.15,0.15,0.15))}</visual>
''')
        for sx, sy, nm in [(0.56,0.56,'pp'),(0.56,-0.56,'pn'),(-0.56,0.56,'np'),(-0.56,-0.56,'nn')]:
            parts.append(f'''        <visual name="pad_corner_{nm}"><pose>{sx} {sy} 0.4415 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.12 0.12 0.003</size></box></geometry>
          {mat((0.85,0.70,0.02),(1.0,0.83,0.05),(0.2,0.15,0.0))}</visual>
''')
    elif carrier:
        # Yellow corner marks on the flat take-off deck (no red, so it is never a YOLO target)
        for sx, sy, nm in [(0.64,0.64,'pp'),(0.64,-0.64,'pn'),(-0.64,0.64,'np'),(-0.64,-0.64,'nn')]:
            parts.append(f'''        <visual name="deck_corner_{nm}"><pose>{sx} {sy} 0.4425 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.10 0.10 0.003</size></box></geometry>
          {mat((0.80,0.65,0.02),(1.0,0.80,0.05),(0.12,0.10,0.0))}</visual>
''')
        parts.append(f'''        <visual name="deck_center_line"><pose>0 0 0.4420 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.80 0.06 0.003</size></box></geometry>
          {mat((0.55,0.55,0.57),(0.85,0.85,0.88),(0.04,0.04,0.04))}</visual>
''')
    else:
        # Distractor roof stripe for variety (visually identifiable as non-target)
        parts.append(f'''        <visual name="roof_stripe"><pose>0 0 0.441 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><box><size>0.35 1.20 0.002</size></box></geometry>
          {mat((0.55,0.55,0.56),(0.78,0.78,0.80),(0.05,0.05,0.05))}</visual>
''')
    parts.append(f'''      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
        <topic>/model/{name}/cmd_vel</topic>
        <link_name>base_link</link_name>
      </plugin>
    </model>
''')
    return "".join(parts)


def lane_markings():
    out = []
    # dashed lane separators at y=±1.5
    for y in (-1.1, 1.1):
        for i in range(-6, 19):
            x = i * 6.0
            out.append(f'''    <model name="dash_{'n' if y>0 else 's'}_{i+6}"><static>true</static><pose>{x} {y} 0.002 0 0 0</pose><link name="l">
        <visual name="v"><geometry><box><size>3.0 0.09 0.004</size></box></geometry>{mat((0.65,0.65,0.65),(0.88,0.88,0.85),(0.08,0.08,0.07))}</visual></link></model>
''')
    # solid road edges at y=±4.6
    for y in (-3.3, 3.3):
        out.append(f'''    <model name="edge_{'n' if y>0 else 's'}"><static>true</static><pose>30 {y} 0.002 0 0 0</pose><link name="l">
        <visual name="v"><geometry><box><size>130 0.10 0.004</size></box></geometry>{mat((0.6,0.6,0.6),(0.82,0.82,0.78),(0.06,0.06,0.05))}</visual></link></model>
''')
    return "\n".join(out)


def main():
    vehicles = []
    # (name, x, y, body colors, roof colors, flags)
    vehicles.append(vehicle_sdf(
        "carrier_a", 0.0, 0.0,
        ((0.035,0.13,0.42),(0.07,0.28,0.72),(0.008,0.03,0.09)),
        ((0.12,0.13,0.15),(0.28,0.30,0.34),(0.015,0.015,0.02)), carrier=True))
    vehicles.append(vehicle_sdf(
        "target_b", 5.0, 2.2,
        ((0.48,0.48,0.50),(0.86,0.86,0.88),(0.06,0.06,0.07)),
        ((0.12,0.05,0.04),(0.28,0.12,0.09),(0.01,0.005,0.002)), target_pad=True))
    vehicles.append(vehicle_sdf(
        "car_c", 2.0, -2.2,
        ((0.03,0.22,0.07),(0.08,0.52,0.18),(0.008,0.04,0.015)),
        ((0.07,0.13,0.08),(0.16,0.32,0.19),(0.01,0.02,0.01))))
    vehicles.append(vehicle_sdf(
        "car_d", -3.0, 2.2,
        ((0.42,0.32,0.03),(0.86,0.68,0.08),(0.07,0.05,0.0)),
        ((0.14,0.12,0.05),(0.30,0.27,0.15),(0.02,0.02,0.01))))
    vehicles.append(vehicle_sdf(
        "car_e", -5.0, -2.2,
        ((0.23,0.11,0.38),(0.50,0.25,0.75),(0.03,0.02,0.06)),
        ((0.10,0.08,0.15),(0.24,0.20,0.32),(0.015,0.01,0.02))))

    world = f'''<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <world name="traffic_mission">
    <physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor><real_time_update_rate>250</real_time_update_rate></physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene><grid>false</grid><ambient>0.52 0.52 0.52 1</ambient><background>0.63 0.72 0.84 1</background><shadows>false</shadows></scene>
    <model name="ground_plane"><static>true</static><link name="link">
      <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>1 1</size></plane></geometry><surface><friction><ode/></friction><bounce/><contact/></surface></collision>
      <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>500 500</size></plane></geometry>
        {mat((0.15,0.16,0.18),(0.23,0.245,0.27),(0.0,0.0,0.0),(0.04,0.04,0.04))}</visual>
      <pose>0 0 0 0 0 0</pose></link><pose>0 0 0 0 0 0</pose><self_collide>false</self_collide></model>
{''.join(vehicles)}
{lane_markings()}
    <!-- A few static roadside reference blocks (none red, none H-patterned) -->
    <model name="roadside_blue_crate"><static>true</static><pose>-8 4.8 0.4 0 0 0.2</pose><link name="l"><visual name="v"><geometry><box><size>1.0 0.8 0.8</size></box></geometry>{mat((0.04,0.12,0.38),(0.08,0.22,0.62),(0.01,0.02,0.06))}</visual></link></model>
    <model name="roadside_green_block"><static>true</static><pose>10 -4.8 0.35 0 0 0.2</pose><link name="l"><visual name="v"><geometry><box><size>0.9 0.9 0.7</size></box></geometry>{mat((0.09,0.24,0.10),(0.16,0.42,0.18),(0.01,0.03,0.01))}</visual></link></model>
    <light name="sunUTC" type="directional"><pose>0 0 500 0 0 0</pose><cast_shadows>false</cast_shadows><intensity>1.05</intensity>
      <direction>0.001 0.625 -0.78</direction><diffuse>0.904 0.904 0.904 1</diffuse><specular>0.271 0.271 0.271 1</specular>
      <attenuation><range>2000</range><linear>0</linear><constant>1</constant><quadratic>0</quadratic></attenuation></light>
    <spherical_coordinates><surface_model>EARTH_WGS84</surface_model><world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg><longitude_deg>8.546163739800146</longitude_deg><elevation>0</elevation></spherical_coordinates>
  </world>
</sdf>
'''
    OUT.write_text(world, encoding="utf-8")
    print("wrote", OUT, len(world), "bytes")


if __name__ == "__main__":
    main()
