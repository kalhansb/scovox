# scovox — two-robot mapping (field setup)

Each robot runs a mapper (`scovox_node`) and a merger (`dscovox_node`). Each
mapper sends its map updates to both mergers. Each merger fuses both robots'
updates into the map its own robot's planner reads:

```
robot A: localiser ─TF─> scovox_node ─/A/scovox_node/scovox_bin─┐
                                                                ├─> dscovox_node on A ─/A/dscovox_node/scovox─> planner on A
robot B: localiser ─TF─> scovox_node ─/B/scovox_node/scovox_bin─┤
                                                                └─> dscovox_node on B ─/B/dscovox_node/scovox─> planner on B
```

Node details, requirements and build: [field_setup.md](field_setup.md).
Below, `<robot>` is the robot's planner `robot_name`.

## 1. What to configure

**Fixed, use as written:** the namespace `/<robot>`, the node names
`scovox_node` and `dscovox_node`, the map key frame `<robot>_map`, and the
shared map frame `map`. Both localisers must publish in `map`.

**Set by your team, for each robot.** These depend on the robot's drivers and
localiser. Take them from the running robot. This repo does not know them,
and the values in `bunker_jetson.yaml` are not for your robots.

| Mapper parameter | Set it to | Find it with |
|---|---|---|
| `input_pointcloud_topic` | The LiDAR driver's own cloud, not a filtered copy. | `ros2 topic list -t \| grep PointCloud2`, then `ros2 topic info -v <topic>` |
| `base_frame` | The body frame the localiser tracks from `map`. | `ros2 run tf2_tools view_frames` |
| `deskew_mode` | `on` if the cloud has a per-point time field (`t`, `time`, `time_stamp` or `timestamp`), otherwise `off`. | `ros2 topic echo --once --field fields <cloud topic>` |
| `imu_topic` (only with `deskew_mode` `on`) | An IMU fixed to the robot: in the LiDAR or on the body. | `ros2 topic list -t \| grep Imu` |
| `deskew_ref_frac` (only with `deskew_mode` `on`) | `0.0` if your localiser deskews each scan before matching it, `0.5` if it matches raw scans. | Your localiser's config. |
| `min_range` | More than the distance from the LiDAR to the farthest part of the robot it sees, so the robot does not map itself. | The robot's dimensions. |

The TF tree must link `map` to the body frame, and the body frame to the
LiDAR frame (the cloud's `header.frame_id`) and to the IMU frame. Each of
these must print a transform:

```bash
ros2 run tf2_ros tf2_echo map <body frame>
ros2 run tf2_ros tf2_echo <body frame> <LiDAR frame>
ros2 run tf2_ros tf2_echo <body frame> <IMU frame>
```

**No topic or frame name may be on both robots, except `map`.** Both robots
share one ROS domain, so a topic name on both feeds each mapper both robots'
scans. A frame name on both makes each robot's poses jump between the two.
With both robots running:

- `ros2 topic info <topic>` must show `Publisher count: 1` for each cloud and
  IMU topic.
- `ros2 run tf2_tools view_frames` must show each frame once.

If a name clashes, rename it on one robot where it is made (the driver's
parameter or its launch namespace). Then use the new name everywhere.

Write each robot's values in the run notes. The traversability map and the
planner need the cloud topic and the frames too.

## 2. Network

Both robots use the same `ROS_DOMAIN_ID`. The `scovox` container limits
discovery to its own robot, so open the mapper and merger shells with:

```bash
docker compose exec -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET scovox bash
```

## 3. Start, on each robot

After the localiser, in this order:

1. **Map key frame**, an identity transform from `map`:
   ```bash
   ros2 run tf2_ros static_transform_publisher --frame-id map --child-frame-id <robot>_map
   ```
   The merger keeps one grid per robot, keyed by this frame. Two robots on
   one frame would overwrite each other's voxels.
2. **Merger**, with the same topic list on both robots:
   ```bash
   ros2 run scovox_mapping dscovox_mapping_node --ros-args \
     -r __ns:=/<robot> -r __node:=dscovox_node \
     -p "input_topics:=['/bunker/scovox_node/scovox_bin','/curt/scovox_node/scovox_bin']" \
     -p map_frame:=map -p pointcloud_min_interval_s:=0.5
   ```
3. **Mapper.** `bunker_jetson.yaml` gives the resolution and map settings,
   which must be the same on both robots. Pass every value from section 1:
   ```bash
   CFG=$(ros2 pkg prefix scovox_mapping)/share/scovox_mapping/config
   ros2 run scovox_mapping scovox_mapping_node --ros-args \
     -r __ns:=/<robot> -r __node:=scovox_node \
     --params-file $CFG/bunker_jetson.yaml \
     -p integration_frame:=<robot>_map \
     -p input_pointcloud_topic:=<cloud topic> \
     -p base_frame:=<body frame> \
     -p deskew_mode:=<on|off> \
     -p imu_topic:=<IMU topic> \
     -p deskew_ref_frac:=<0.0|0.5> \
     -p min_range:=<m, with a decimal point>
   ```
   With `deskew_mode:=off`, leave out `imu_topic` and `deskew_ref_frac`.

Do not load `dscovox_params.yaml` or `scovox_robot_share.yaml` (section 4).

## 4. Height band: leave it off

`share_roi_z_min` / `share_roi_z_max` (`0` / `0` is off) drop map points
outside an absolute height band, and the merger also drops its own robot's.
The planner's band moves with the robot, so a fixed band crops the map the
planner reads on sloping ground. The −0.5 … 2.0 m band in
`scovox_robot_share.yaml` and `dscovox_params.yaml` is for flat ground only.

## 5. Check

With both robots running, on each robot:

| Check | Expect | If not |
|---|---|---|
| merger console at start | `DSCovoxNode started: 2 inputs, frame='map'` | The `input_topics` override was not taken. |
| merger console | `dscovox: new robot source '<robot>_map' joined the fused map …` for each robot, the second ending `(now 2 sources)` | Only its own: the other robot's updates do not arrive (section 2, next row). Stuck at `now 1 source` while both arrive: both mappers have the same `integration_frame`. |
| `ros2 topic hz /<other robot>/scovox_node/scovox_bin` | about 2 Hz while that robot moves | The other mapper is not running, or the network does not reach it. |
| `ros2 run tf2_ros tf2_echo <robot>_map <body frame>` | a pose | Without it every scan is dropped, with no warning. |
| mapper console | no `No subscriber on …` after the first seconds | No merger subscribes: not running, or its `input_topics` do not match. |
| mapper console | no repeated `no exact-stamp TF for …` | TF does not reach the LiDAR frame at scan time. |
| mapper console, with deskew on | no repeated `deskew on but IMU/extrinsic not ready …`, `deskew: extrinsic … not in TF yet` or `… has no per-point time field` | Wrong IMU topic, no TF to the IMU frame, or no time field (set `deskew_mode:=off`). |
| `ros2 param get /<robot>/dscovox_node share_roi_z_max`, and for `/<robot>/scovox_node` | `0.0` | A height band is set (section 4). |
| RViz: `/<robot>/dscovox_node/pointcloud` | the ground both robots have mapped | A trail of voxels along a robot's path: raise that robot's `min_range`. |

## When the link drops

Nothing needs doing. Each mapper keeps its last 50 updates (25 s) for a
merger it cannot reach and sends them when the link returns. After a longer
break it sends that merger its whole map.
