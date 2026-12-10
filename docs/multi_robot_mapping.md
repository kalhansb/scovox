# scovox — two-robot mapping (field setup)

How to set up the shared map on two robots. Each robot runs a mapper
(`scovox_node`) and a merger (`dscovox_node`). Each mapper sends its map
updates to both mergers, and each merger fuses both robots' updates into the
map its own robot's planner reads:

```
robot A: localiser ─TF─> scovox_node ─/A/scovox_node/scovox_bin─┐
                                                                ├─> dscovox_node on A ─/A/dscovox_node/scovox─> planner on A
robot B: localiser ─TF─> scovox_node ─/B/scovox_node/scovox_bin─┤
                                                                └─> dscovox_node on B ─/B/dscovox_node/scovox─> planner on B
```

What each node does, the requirements and the build are in
[field_setup.md](field_setup.md). This doc covers what two robots add: the
names, the network, the start commands and the checks.

## 1. Names

There are two kinds of names.

**Chosen here, the same at every deployment.** Each robot's namespace is its
planner `robot_name` (`/bunker`, `/curt`), the node names are `scovox_node`
and `dscovox_node`, and each robot's map key frame is `<robot>_map`. The
mapper's update topic `/<robot>/scovox_node/scovox_bin` and the merger's map
`/<robot>/dscovox_node/scovox` (the topic the planner reads) follow from
them, so the commands below spell them out.

**Set by each robot's drivers and localiser: look them up.** The LiDAR cloud
topic, the IMU topic and the robot's frames differ between robots and can
change with a driver or launch file. Do not copy them from this doc, from a
config file or from the other robot. `bunker_jetson.yaml` holds the names
recorded on bunker for a bag (`/hesai/points`, `/imu/data`, `base_link`):
they are examples, not settings.

### Look up each robot's names

On each robot, with its drivers and localiser running, in a shell where ROS
is sourced:

1. **LiDAR cloud topic** (`input_pointcloud_topic`).
   ```bash
   ros2 topic list -t | grep sensor_msgs/msg/PointCloud2
   ```
   Pick the LiDAR driver's own cloud. Leave out clouds made from it (filtered,
   downsampled or ground clouds, and those from the traversability map or
   scovox). Then check it:
   ```bash
   ros2 topic info -v <cloud topic>        # the publisher is the LiDAR driver
   ros2 topic hz <cloud topic>             # the LiDAR's rotation rate
   ros2 topic echo --once --field header.frame_id <cloud topic>   # the LiDAR frame
   ros2 topic echo --once --field fields <cloud topic>            # the point fields
   ```
   The fields must include a per-point time, named `t`, `time`, `time_stamp`
   or `timestamp`. Without it the mapper cannot deskew: it warns
   `deskew_mode=on but cloud … has no per-point time field` and maps the
   uncorrected scans.
2. **IMU topic** (`imu_topic`).
   ```bash
   ros2 topic list -t | grep sensor_msgs/msg/Imu
   ros2 topic hz <IMU topic>               # well above the LiDAR's rate
   ros2 topic echo --once --field header.frame_id <IMU topic>     # the IMU frame
   ```
   Use the IMU inside the LiDAR or one fixed to the robot's body. The mapper
   uses its gyro to deskew the scans.
3. **Frames.** Draw the TF tree:
   ```bash
   ros2 run tf2_tools view_frames          # writes frames_<date>.pdf
   ```
   Follow it from `map` through the localiser's odometry frame to the robot's
   **body frame** (`base_frame`). That is the frame the localiser tracks and
   the one the planner uses as this robot's `base_frame`. The LiDAR and IMU
   frames from steps 1 and 2 must hang below it:
   ```bash
   ros2 run tf2_ros tf2_echo map <body frame>             # changes as the robot moves
   ros2 run tf2_ros tf2_echo <body frame> <LiDAR frame>   # fixed mounting offset
   ros2 run tf2_ros tf2_echo <body frame> <IMU frame>     # fixed mounting offset
   ```

Write the names down (the run notes are a good place):

| Name | Parameter | bunker | curt |
|---|---|---|---|
| LiDAR cloud topic | `input_pointcloud_topic` | | |
| LiDAR frame | | | |
| IMU topic | `imu_topic` | | |
| IMU frame | | | |
| Odometry frame | | | |
| Body frame | `base_frame` | | |

### Make sure no name is used on both robots

Both robots share one network and one `ROS_DOMAIN_ID`, so a name used on both
robots is one topic or one frame:

- **The same sensor topic on both robots:** each mapper receives both robots'
  scans or IMU messages.
- **The same frame on both robots** (for example both odometry frames called
  `odom`, or both IMU frames called `imu`): TF holds one frame with two sets
  of poses, and each robot's poses jump between them.

Only `map` is shared, because both localisers use the same ground-truth map.
Every other entry in the two columns must differ. With both robots running,
check from either robot, in a shell that reaches the other robot (section 2):

```bash
ros2 topic info <topic>            # Publisher count: 1, for each cloud and IMU topic in the table
ros2 run tf2_tools view_frames     # every frame except map appears once, with one parent
```

If a name is on both robots, change it on one robot where it is made (the
driver's topic or frame parameter, or the namespace its launch starts it in).
Then use the new name everywhere it is read: these commands, the localiser,
the traversability map, nav2 and the planner.

## 2. Network

The mapper and merger must reach the other robot: each mapper's updates go to
both mergers. Use the same `ROS_DOMAIN_ID` on both robots. The `scovox`
container limits discovery to its own robot
(`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` in `compose.yaml`), so open the
shells that run the mapper and merger with
`ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`:

```bash
docker compose exec -e ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET scovox bash
```

## 3. Start, on each robot

Start the localiser first. Then, in this order, with `<robot>` the robot's
name and the other placeholders from your table:

1. **Map key frame**, an identity transform from `map`:
   ```bash
   ros2 run tf2_ros static_transform_publisher --frame-id map --child-frame-id <robot>_map
   ```
   The merger keeps one grid per robot, keyed by the frame the robot's
   updates are stamped with, which is the mapper's `integration_frame`. Each
   update replaces the voxels it carries in that grid. Two robots both on
   `map` would share one grid and overwrite each other's voxels instead of
   fusing them. `<robot>_map` is `map` under the robot's own name.
2. **Merger**, listing both robots' update topics, the same list on both
   robots:
   ```bash
   ros2 run scovox_mapping dscovox_mapping_node --ros-args \
     -r __ns:=/<robot> -r __node:=dscovox_node \
     -p "input_topics:=['/bunker/scovox_node/scovox_bin','/curt/scovox_node/scovox_bin']" \
     -p map_frame:=map -p pointcloud_min_interval_s:=0.5
   ```
   Do not load `dscovox_params.yaml`: its topics are `/robot1` and `/robot2`,
   and it sets a height band (section 4).
3. **Mapper**, scovox's field config with this robot's names:
   ```bash
   CFG=$(ros2 pkg prefix scovox_mapping)/share/scovox_mapping/config
   ros2 run scovox_mapping scovox_mapping_node --ros-args \
     -r __ns:=/<robot> -r __node:=scovox_node \
     --params-file $CFG/bunker_jetson.yaml \
     -p integration_frame:=<robot>_map \
     -p input_pointcloud_topic:=<cloud topic> \
     -p imu_topic:=<IMU topic> \
     -p base_frame:=<body frame>
   ```
   Pass all three names on both robots, even where they match the file. Use
   `bunker_jetson.yaml` on both robots, so the resolution (0.20 m) and the
   evidence settings are the same; leave its other values as they are, with
   one exception. Its `deskew_ref_frac: 0.5` assumes the localiser matches each
   raw scan as recorded (hmr_localisation's `lidar_localization_ros2` with
   `use_continuous_time_deskew: false`). On a robot whose localiser deskews
   the scans itself, add `-p deskew_ref_frac:=0.0`. Do not add
   `scovox_robot_share.yaml`: it sets a height band (section 4).

## 4. Height band: leave it off

Both nodes can drop map points outside a height band in the map frame
(`share_roi_z_min`, `share_roi_z_max`; the `0` / `0` default is off). Leave it
off. The merger applies the band to its own robot's updates too, so it crops
the map the planner reads. The planner's height band moves with the robot
(`terrain_relative_z`), so a share band would have to cover the site's whole
ground range plus the planner's band. The −0.5 … 2.0 m band in
`scovox_robot_share.yaml` and `dscovox_params.yaml` suits flat ground only. At
the gt_map site the ground inside the planner's area box runs from about
z −6 m to +8 m.

## 5. Check

With both robots running, on each robot:

| Check | Expect | If not |
|---|---|---|
| merger console at start | `DSCovoxNode started: 2 inputs, frame='map'` | The `input_topics` override was not taken. |
| merger console | `dscovox: new robot source '<robot>_map' joined the fused map …` for each robot, the second ending `(now 2 sources)` | Only its own robot: the other robot's updates do not arrive (section 2, and the next row). Stuck at `now 1 source` while both robots' updates arrive: the two mappers have the same `integration_frame`. |
| `ros2 topic hz /<other robot>/scovox_node/scovox_bin` | about 2 Hz while that robot moves | The other robot's mapper is not running, or the network does not reach it. |
| `ros2 run tf2_ros tf2_echo <robot>_map <body frame>` | a pose | A missing body frame drops every scan without a warning, and the map stays empty. |
| mapper console, after the first few seconds | no `No subscriber on …` | No merger subscribes: it is not running, or its `input_topics` do not match the mapper's namespace and node name. |
| mapper console | no repeated `no exact-stamp TF for …` | TF does not reach the LiDAR frame at scan time: check the frames and the map key frame. |
| mapper console | no repeated `deskew on but IMU/extrinsic not ready …` or `deskew: extrinsic … not in TF yet` | Wrong IMU topic, or no TF between the IMU and LiDAR frames. The map is still built, from scans that are not deskewed. |
| `ros2 param get /<robot>/dscovox_node share_roi_z_max`, and the same for `/<robot>/scovox_node` | `0.0` | A height band is set (section 4). |
| RViz: `/<robot>/dscovox_node/pointcloud` | the ground both robots have mapped | |

## When the link drops

Nothing needs doing. Each mapper keeps its last 50 updates (25 s at 2 Hz) for
a merger it cannot reach, and sends them when the link returns. If the link
is down long enough for DDS to drop the connection, the mapper sends that
merger its whole map when the connection comes back.
