#!/usr/bin/env python3
"""CARLA 지도에서 T안 진단용 의미/도로점 기하를 추출한다.

Lee 지시 2026-12-30 17:16 KST. 기존 수집 데이터에는 의미 카메라가
없으므로(semantic=false), 같은 프레임의 자차 위치에 CARLA 지도
(OpenDRIVE)의 차선 종류·차선 표시·횡단보도·교차로와 도로점
중심선/방향을 정렬해 진단 입력으로 쓴다. 실차 입력이 아니며,
동적 차량·건물 의미 라벨은 포함하지 않는다.
"""
import argparse
import json
import os
import time

import carla
import numpy as np


MAPS = {
    "Carla/Maps/Town10HD_Opt": "Town10HD_Opt",
    "Carla/Maps/Town12/Town12": "Town12",
    "Carla/Maps/Town15/Town15": "Town15",
}


def enum_name(v):
    return getattr(v, "name", str(v))


def export_map(client, load_name, out_dir):
    print("load", load_name, flush=True)
    world = client.load_world(load_name)
    cmap = world.get_map()
    print("loaded", cmap.name, flush=True)
    roads = cmap.get_roads()
    rows = []
    lane_type_counts = {}
    marking_counts = {}
    t0 = time.time()
    for ri, road in enumerate(roads):
        try:
            wps = road.get_waypoints(0.5, carla.LaneType.Any)
        except Exception as e:
            print("road any failed", road.id, repr(e), flush=True)
            wps = road.get_waypoints(0.5, carla.LaneType.Driving)
        for wp in wps:
            loc = wp.transform.location
            rot = wp.transform.rotation
            lt = enum_name(wp.lane_type)
            lane_type_counts[lt] = lane_type_counts.get(lt, 0) + 1
            for side, mk in (("left", wp.left_lane_marking),
                             ("right", wp.right_lane_marking)):
                key = f"{side}:{enum_name(mk.type)}/{enum_name(mk.color)}"
                marking_counts[key] = marking_counts.get(key, 0) + 1
            rows.append([
                loc.x, loc.y, loc.z, rot.yaw, wp.lane_width,
                wp.road_id, wp.section_id, wp.lane_id, wp.s,
                int(bool(wp.is_junction)), int(wp.lane_type),
                int(wp.left_lane_marking.type),
                int(wp.left_lane_marking.color),
                float(wp.left_lane_marking.width),
                int(wp.right_lane_marking.type),
                int(wp.right_lane_marking.color),
                float(wp.right_lane_marking.width),
                int(wp.junction_id),
            ])
        if ri % 200 == 0:
            print("road", ri, "/", len(roads), "points", len(rows),
                  "sec", round(time.time() - t0, 1), flush=True)
    arr = np.asarray(rows, dtype=np.float64)
    # 같은 차선 안에서 s 순서로 정렬해 연속 구간을 만들 수 있게 한다.
    order = np.lexsort((arr[:, 8], arr[:, 7], arr[:, 6], arr[:, 5]))
    arr = arr[order]
    crosswalks = []
    try:
        # 평탄한 Location 목록이며, 각 다각형은 첫 점 반복으로 닫힌다.
        flat = cmap.get_crosswalks()
        i = 0
        while i < len(flat):
            start = flat[i]
            poly = [[start.x, start.y, start.z]]
            i += 1
            while i < len(flat) and flat[i].distance(start) > 1e-3:
                poly.append([flat[i].x, flat[i].y, flat[i].z])
                i += 1
            i += 1  # 닫는 중복점
            if len(poly) >= 3:
                crosswalks.append(np.asarray(poly, dtype=np.float64))
        print("crosswalk points", len(flat), "polygons", len(crosswalks),
              flush=True)
    except Exception as e:
        print("crosswalks failed", repr(e), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, load_name + ".npz")
    np.savez_compressed(
        path,
        points=arr,
        crosswalk_starts=np.asarray(
            [0] + list(np.cumsum([len(x) for x in crosswalks])),
            dtype=np.int64),
        crosswalk_points=(np.concatenate(crosswalks)
                          if crosswalks else np.zeros((0, 3))),
        columns=np.asarray([
            "x", "y", "z", "yaw_deg", "lane_width", "road_id",
            "section_id", "lane_id", "s", "is_junction", "lane_type",
            "left_mark_type", "left_mark_color", "left_mark_width",
            "right_mark_type", "right_mark_color", "right_mark_width",
            "junction_id"]),
    )
    meta = {
        "load_name": load_name,
        "map_name": cmap.name,
        "roads": len(roads),
        "points": int(len(arr)),
        "crosswalks": len(crosswalks),
        "lane_type_counts": lane_type_counts,
        "marking_counts": marking_counts,
        "lane_type_values": {k: int(v)
                             for k, v in carla.LaneType.names.items()},
        "marking_type_values": {k: int(v) for k, v in
                                carla.LaneMarkingType.names.items()},
        "marking_color_values": {k: int(v) for k, v in
                                 carla.LaneMarkingColor.names.items()},
        "path": path,
        "sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, load_name + ".json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", nargs="*", default=list(MAPS.values()))
    args = ap.parse_args()
    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    print("available", client.get_available_maps(), flush=True)
    metas = [export_map(client, m, args.out) for m in args.maps]
    with open(os.path.join(args.out, "summary_export.json"), "w") as f:
        json.dump(metas, f, ensure_ascii=False, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
