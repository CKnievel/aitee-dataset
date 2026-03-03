"""
PreprocessingNetlist.py – Preprocessing and netlist generation for hand-drawn circuits.

This module contains all functions for:
    - Image preprocessing (resize)
    - Object detection (via YOLO)
    - Edge and contour detection
    - Connection line computation and filtering
    - Intersection calculation with bounding boxes
    - Netlist generation from detected connections
    - Visualization functions for each intermediate step
"""

import sys
import math
import itertools
from collections import defaultdict

import cv2
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from pathlib import Path

# ════════════════════════════════════════════════════════════════════════════════
# Visualization Config (set from main.py)
# ════════════════════════════════════════════════════════════════════════════════
VIS_OUTPUT_DIR = None  # Path to save visualizations (None = use cv2.imshow)
VIS_CURRENT_STEM = ""  # Current image name stem for file naming


# ════════════════════════════════════════════════════════════════════════════════
# Image Preprocessing
# ════════════════════════════════════════════════════════════════════════════════

def resize_image(image, target_width, target_height):
    """Scales an image proportionally to the target size (preserves aspect ratio)."""
    aspect_ratio = image.shape[1] / image.shape[0]
    target_aspect_ratio = target_width / target_height

    if aspect_ratio > target_aspect_ratio:
        resized_height = int(target_width / aspect_ratio)
        resized_image = cv2.resize(image, (target_width, resized_height))
    else:
        resized_width = int(target_height * aspect_ratio)
        resized_image = cv2.resize(image, (resized_width, target_height))

    return resized_image


# ════════════════════════════════════════════════════════════════════════════════
# Object Detection
# ════════════════════════════════════════════════════════════════════════════════

def calculate_center(class_id, tracking_id, x1, y1, x2, y2):
    """Calculates the center coordinates of a bounding box.

    Returns:
        list: [center_x, center_y, tracking_id, class_id]
    """
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return [center_x, center_y, tracking_id, class_id]


def use_yolo(results, image, output_image2, min_point_distance=10):
    """Evaluates YOLO results and categorizes detected objects.

    Each bounding box is assigned a unique tracking ID.
    Detected bounding boxes are covered in white so that only
    connection lines remain for edge extraction.

    Args:
        results:            YOLO detection results.
        image:              Input image (modified: bounding boxes covered in white).
        output_image2:      Copy of the original image for display purposes.
        min_point_distance: Minimum distance for merging nearby points.

    Returns:
        Tuple: (bounding_boxes_two_poles, bounding_boxes_ident, corners_crossings,
                pos_labels, pos_components, image_boundingbox)
    """
    image_boundingbox = image.copy()
    bounding_boxes_two_poles = []
    bounding_boxes_ident = []
    corners_crossings = []
    pos_components = []
    pos_labels = []
    tracking_ids = defaultdict(lambda: len(tracking_ids))

    for i, box in enumerate(results[0].boxes):
        x1, y1, x2, y2 = box.xyxy.tolist()[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        tracking_id = tracking_ids[i] + 1
        class_id = int(box.cls.item())

        # Components and current arrows → save positions
        if class_id in (2, 4, 5, 7):
            pos_components.append(calculate_center(class_id, tracking_id, x1, y1, x2, y2))

        # Labels → save positions
        if class_id in (6, 7, 8, 10):
            pos_labels.append(calculate_center(class_id, tracking_id, x1, y1, x2, y2))

        # Corners and crossings → save center points
        if class_id == 0:
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            corners_crossings.append((center_x, center_y))

        # Cover bounding boxes in white (except corners and current arrows)
        if not (class_id == 0 or class_id == 7):
            padding = 2
            cv2.rectangle(image, (x1 - padding, y1 - padding), (x2 + padding, y2 + padding), (255, 255, 255), -1)

        # Save two-poles
        if class_id in (2, 4, 5):
            bounding_boxes_two_poles.append((x1, y1, x2, y2, class_id, tracking_id))

        # Save two-pole labels
        if class_id in (6, 8, 9):
            bounding_boxes_ident.append((x1, y1, x2, y2, class_id, tracking_id))

    """
    # Visualization: only components on white background
    for i, box in enumerate(results[0].boxes):
        x1, y1, x2, y2 = box.xyxy.tolist()[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        class_id = int(box.cls.item())
        if not (class_id == 0 or class_id == 7 or class_id == 2 or class_id == 4 or class_id == 5):
            padding = 2
            cv2.rectangle(image_boundingbox, (x1 - padding, y1 - padding), (x2 + padding, y2 + padding), (255, 255, 255), -1)
        height = 700
        width = 700
        channels = 3
        white_image = np.ones((height, width, channels), dtype=np.uint8) * 255
        image_boundingbox = white_image.copy()
        for i, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = box.xyxy.tolist()[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            class_id = int(box.cls.item())
            if class_id in (2, 4, 5):
                roi = output_image2[y1:y2, x1:x2]
                image_boundingbox[y1:y2, x1:x2] = roi
                cv2.rectangle(image_boundingbox, (x1, y1), (x2, y2), (0, 0, 0), 2)
    """

    """
    # Debug: print grouping
    print("Component positions:")
    for pos_component in pos_components:
        print(pos_component)
    print("Label positions:")
    for pos_label in pos_labels:
        print(pos_label)
    """

    # cv2.putText(image_boundingbox, 'Class ID (red)', (70, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    # cv2.putText(image_boundingbox, 'Tracking ID (green)', (70, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # show_image(image_boundingbox)

    corners_crossings = filter_close_points(corners_crossings, min_point_distance)
    return bounding_boxes_two_poles, bounding_boxes_ident, corners_crossings, pos_labels, pos_components, image_boundingbox


# ════════════════════════════════════════════════════════════════════════════════
# Utility Functions
# ════════════════════════════════════════════════════════════════════════════════

def euclidean_distance(point1, point2):
    """Calculates the Euclidean distance between two points."""
    x1, y1 = point1
    x2, y2 = point2
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


def distance(point1, point2):
    """Calculates the Euclidean distance (NumPy variant)."""
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def filter_close_points(points, min_distance):
    """Filters points that are too close to each other (KD-Tree based).

    Keeps the first point of each group and removes all points
    within min_distance.

    Args:
        points:       List of (x, y) points.
        min_distance: Minimum distance between two points.

    Returns:
        list: Filtered points.
    """
    kdtree = KDTree(points)
    filtered_points = []
    filtered_indices = set()

    for i, point in enumerate(points):
        if i not in filtered_indices:
            indices = kdtree.query_ball_point(point, min_distance)
            filtered_points.append(tuple(point))
            for idx in indices:
                filtered_indices.add(idx)

    return filtered_points


def interpolate_line(line, n):
    """Subdivides a line into n evenly distributed points.

    Args:
        line: Tuple ((x1, y1), (x2, y2)).
        n:    Number of interpolation points.

    Returns:
        list: List of (x, y) points along the line.
    """
    interpolated_points = []
    for i in range(n):
        x = line[0][0] + (line[1][0] - line[0][0]) * i / (n - 1)
        y = line[0][1] + (line[1][1] - line[0][1]) * i / (n - 1)
        interpolated_points.append((int(x), int(y)))
    return interpolated_points


# ════════════════════════════════════════════════════════════════════════════════
# Edge Extraction and Line Computation
# ════════════════════════════════════════════════════════════════════════════════

def create_edges(image, divider_contours, canny_low=15, canny_high=100):
    """Generates edges and contours from the input image.

    Uses Canny edge detection followed by dilation/erosion.
    Contours are reduced by the factor divider_contours.

    Args:
        image:            Input image.
        divider_contours: Reduction factor for contour points (e.g., 4 = keep every 4th point).
        canny_low:        Lower threshold for Canny edge detection (lower = more sensitive).
        canny_high:       Upper threshold for Canny edge detection.

    Returns:
        Tuple: (edges, reduced_contours)
    """
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.erode(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # show_image(edges)

    reduced_contours = []
    for contour in contours:
        reduced_contours.append(contour[::divider_contours])

    return edges, reduced_contours


# ════════════════════════════════════════════════════════════════════════════════
# Connection Line Computation
# ════════════════════════════════════════════════════════════════════════════════

def generate_all_lines(corners_crossings, min_point_distance=10):
    """Generates all possible connection lines between corners/crossings.

    Forms pairwise combinations of all filtered points.

    Args:
        corners_crossings:  List of (x, y) corner points.
        min_point_distance: Minimum distance for merging nearby points.

    Returns:
        list: List of lines as ((x1, y1), (x2, y2)).
    """
    filtered_points = filter_close_points(corners_crossings, min_point_distance)
    point_combinations = itertools.combinations(filtered_points, 2)

    all_lines = []
    for combination in point_combinations:
        all_lines.append(combination)
    return all_lines


def remove_unnecessary_lines(connections, tolerance_deg=20):
    """Removes redundant lines that are covered by two shorter sub-lines.

    If a long line runs parallel to two shorter lines and all three
    lines share the same three points, the long line is removed.

    Args:
        connections: List of lines.

    Returns:
        list: Cleaned list without redundant lines.
    """

    def line_length(line):
        (x1, y1), (x2, y2) = line
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def line_angle(line):
        """Calculates the direction angle of a line in degrees (0°–180°)."""
        (x1, y1), (x2, y2) = line
        return math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1)))

    def angle_between_lines(line1, line2):
        """Calculates the included angle (0°–90°) between two lines."""
        a1 = line_angle(line1)
        a2 = line_angle(line2)
        diff = abs(a1 - a2)
        if diff > 90:
            diff = 180 - diff
        return diff

    def are_parallel(line1, line2):
        return angle_between_lines(line1, line2) <= tolerance_deg

    def is_covered_by(line1, line2, line3):
        points = {line1[0], line1[1], line2[0], line2[1], line3[0], line3[1]}
        return len(points) == 3

    to_remove = set()

    for i, line1 in enumerate(connections):
        for j, line2 in enumerate(connections):
            if i != j and are_parallel(line1, line2):
                for k, line3 in enumerate(connections):
                    if k != i and k != j and are_parallel(line1, line3) and is_covered_by(line1, line2, line3):
                        if line_length(line1) > line_length(line2) and line_length(line1) > line_length(line3):
                            to_remove.add(line1)

    return [line for line in connections if line not in to_remove]


def compute_connections2(lines, contours, bounding_boxes, threshold_loss):
    """Evaluates connection lines based on their distance to contour points (loss).

    Each line is interpolated into 20 points. For each point, the minimum
    distance to the nearest contour is calculated. The sum of distances^4 yields the loss.
    Lines with loss < threshold_loss are considered correct connections.

    Args:
        lines:           Candidate lines.
        contours:        Reduced contours from the image.
        bounding_boxes:  Bounding boxes of two-poles.
        threshold_loss:  Threshold for the loss.

    Returns:
        Tuple: (filtered_lines, lines_with_loss)
    """
    lines_with_loss = []
    filtered_lines = []
    loss_for_vis = []

    for line in lines:
        interpolated_line = interpolate_line(line, 20)
        loss = 0

        for point in interpolated_line:
            min_distance = float('inf')
            for contour in contours:
                for contour_point in contour:
                    dist = distance(point, tuple(contour_point[0]))
                    if dist < min_distance:
                        min_distance = dist
            # Points inside a bounding box have distance 0
            for bbox in bounding_boxes:
                x1, y1, x2, y2 = bbox[:4]
                if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
                    min_distance = 0
            loss += min_distance ** 4

        loss_for_vis.append(int(loss))
        lines_with_loss.append({'line': line, 'loss': loss})

        if loss < threshold_loss:
            filtered_lines.append(line)

    return filtered_lines, lines_with_loss


# ════════════════════════════════════════════════════════════════════════════════
# Intersection Calculation and Line Segmentation
# ════════════════════════════════════════════════════════════════════════════════

def find_intersections_with_boxes(lines, bounding_boxes):
    """Calculates intersections between connection lines and bounding boxes.

    For each bounding box, four edge lines are generated (top, bottom, left, right).
    Then each connection line is checked for edge intersections.

    Args:
        lines:          Correct connection lines.
        bounding_boxes: List of (x1, y1, x2, y2, class_id, tracking_id).

    Returns:
        Tuple: (lines_with_connections_between, lines_not_used, two_pole_points)
    """
    two_pole_points = []

    # Generate edge lines of bounding boxes
    box_lines = []
    for box in bounding_boxes:
        x1, y1, x2, y2, class_id, tracking_id = box
        box_lines.append([(x1, y1), (x2, y1), (class_id, tracking_id, 1)])  # Top edge
        box_lines.append([(x1, y2), (x2, y2), (class_id, tracking_id, 2)])  # Bottom edge
        box_lines.append([(x1, y1), (x1, y2), (class_id, tracking_id, 3)])  # Left edge
        box_lines.append([(x2, y1), (x2, y2), (class_id, tracking_id, 4)])  # Right edge

    # Calculate intersections
    for line in lines:
        for box_line in box_lines:
            x1, y1 = line[0]
            x2, y2 = line[1]
            x3, y3 = box_line[0]
            x4, y4 = box_line[1]
            class_id, tracking_id, position = box_line[2]

            denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if denominator != 0:
                t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
                u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denominator
                if 0 <= t <= 1 and 0 <= u <= 1:
                    ix = int(x1 + t * (x2 - x1))
                    iy = int(y1 + t * (y2 - y1))
                    two_pole_points.append((ix, iy, class_id, tracking_id, position, line))

    # Group by object ID
    segment_dict = {}
    for segment in two_pole_points:
        obj_id = segment[3]
        if obj_id not in segment_dict:
            segment_dict[obj_id] = []
        segment_dict[obj_id].append(segment)
    grouped_segments = list(segment_dict.values())

    # Prepare lines with bounding box crossings
    lines_with_connections_between = []
    if two_pole_points is None:
        print("No intersections with bounding boxes found.")
        return

    for two_pole_node in grouped_segments:
        if len(two_pole_node) == 2:
            x1, y1, class_id, tracking_id, pos1, line = two_pole_node[0]
            x2, y2, _,        _,           pos2, _    = two_pole_node[1]
            lines_with_connections_between.append(
                ((x1, y1, pos1), (x2, y2, pos2), line, tracking_id, class_id)
            )
        else:
            print("Only one intersection point")

    # Determine lines without bounding box intersections
    lines_used = sorted([item[2] for item in lines_with_connections_between])
    lines_used_sorted = [sorted([tuple(l[0]), tuple(l[1])]) for l in lines_used]
    all_lines_sorted = [sorted([tuple(l[0]), tuple(l[1])]) for l in lines]
    unused_lines = [l for l in all_lines_sorted if l not in lines_used_sorted]

    # Remove duplicates
    lines_not_used = []
    for line in unused_lines:
        sorted_line = sorted(line)
        if sorted_line not in lines_not_used:
            lines_not_used.append(sorted_line)

    return lines_with_connections_between, lines_not_used, two_pole_points


def split_lines_on_boundingboxes(lines_with_connections_between):
    """Splits continuous lines at bounding box boundaries.

    Each line passing through one or more bounding boxes is split into
    segments. Segments inside bounding boxes are removed.
    Each segment contains complete information for netlist generation.

    Args:
        lines_with_connections_between: Lines with their bounding box intersection points.

    Returns:
        list: List of line segments (one group per crossing).
    """
    lines_around_boundingboxes = []
    grouped_lines = {}

    # Group lines with all their intersection points
    for info in lines_with_connections_between:
        line = tuple(info[2])
        if line not in grouped_lines:
            grouped_lines[line] = []
        grouped_lines[line].append((info[0], info[1], info[3], info[4]))

    # Split each line into segments
    for line, intersections in grouped_lines.items():
        lines_around_boundingboxes.append(splitting_algorithm(line, intersections))

    return lines_around_boundingboxes


def splitting_algorithm(solid_line, intersections):
    """Splits a continuous line into segments around bounding boxes.

    Algorithm:
        1. Extract start and end points of the line
        2. Sort intersection points by distance to start point
        3. Iteratively create segments from current start to next intersection
        4. Skip segments inside bounding boxes
        5. Repeat until end point is reached

    Args:
        solid_line:    Continuous line ((x1,y1), (x2,y2)).
        intersections: All intersection points of this line with bounding boxes.

    Returns:
        list: Line segments with complete node information.
    """
    longest_distance = 0
    line_segments = []
    shortest_distance = sys.maxsize
    farthest_point_on_line = None
    start_point_line = solid_line[0]
    end_point_line = solid_line[1]
    node_used = []

    # Sort intersection points by distance to start point
    for x in intersections:
        intersections = sorted(intersections, key=lambda x: euclidean_distance(start_point_line, x[0][:2]))

    try:
        while not np.array_equal(start_point_line[:2], end_point_line):
            for point_node in intersections:
                list_empty = True

                # Check if start point is a tuple with additional information
                if isinstance(start_point_line[0], tuple):
                    if not point_node[:2][0][:2] in node_used:
                        distance1 = euclidean_distance(start_point_line[0][:2], point_node[:2][0][:2])
                        list_empty = False
                    if not point_node[:2][1][:2] in node_used:
                        distance2 = euclidean_distance(start_point_line[0][:2], point_node[:2][1][:2])
                        list_empty = False
                else:
                    if not point_node[:2][0][:2] in node_used:
                        distance1 = euclidean_distance(start_point_line, point_node[:2][0][:2])
                        list_empty = False
                    if not point_node[:2][1][:2] in node_used:
                        distance2 = euclidean_distance(start_point_line, point_node[:2][1][:2])
                        list_empty = False

                if distance1 < distance2:
                    if distance1 < shortest_distance and list_empty == False:
                        shortest_distance = distance1
                        new_endpoint_info = point_node[:1] + point_node[2:]
                        farthest_point_on_line = tuple((start_point_line, new_endpoint_info))
                        line_segments.append(farthest_point_on_line)
                        start_point_line = new_endpoint_info
                        node_used.append(point_node[:2][0][:2])

                        # Skip bounding box
                        if not point_node[:0] + point_node[1:] in node_used:
                            start_point_line = point_node[:0] + point_node[1:]
                            node_used.append(start_point_line[:2][0][:2])
                else:
                    if distance2 < shortest_distance and list_empty == False:
                        shortest_distance = distance2
                        new_endpoint_info = point_node[:0] + point_node[1:]
                        farthest_point_on_line = tuple((start_point_line, new_endpoint_info))
                        line_segments.append(farthest_point_on_line)
                        start_point_line = new_endpoint_info
                        node_used.append(point_node[:2][1][:2])

                        # Skip bounding box
                        if not point_node[:1] + point_node[2:] in node_used:
                            start_point_line = point_node[:1] + point_node[2:]
                            node_used.append(start_point_line[:1][0][:2])

                shortest_distance = sys.maxsize

                # All points consumed → create final line to end point
                if list_empty == True and end_point_line != start_point_line:
                    farthest_point_on_line = tuple((start_point_line, end_point_line))
                    line_segments.append(farthest_point_on_line)
                    start_point_line = end_point_line

    except ValueError as e:
        print(f"Error comparing points: {e}")

    return line_segments


# ════════════════════════════════════════════════════════════════════════════════
# Netlist Generation
# ════════════════════════════════════════════════════════════════════════════════

def assign_lines_to_clusters(clusters, lines):
    """Assigns lines to their corresponding clusters (net nodes).

    A line belongs to a cluster if both endpoints are contained
    in the same cluster.

    Args:
        clusters: List of connected components (sets of points).
        lines:    All lines (with or without additional information).

    Returns:
        dict: Cluster index → list of associated lines.
    """
    cluster_lines = {i: [] for i in range(len(clusters))}

    for line in lines:
        start_point = line[0][0][:2] if len(line[0]) > 2 else line[0]
        end_point = line[1][0][:2] if len(line[1]) > 2 else line[1]

        start_cluster = None
        end_cluster = None

        for i, cluster in enumerate(clusters):
            if start_point in cluster:
                start_cluster = i
            if end_point in cluster:
                end_cluster = i

        if start_cluster is not None and end_cluster is not None and start_cluster == end_cluster:
            cluster_lines[start_cluster].append(line)

    return cluster_lines


def create_netlist(lines_around_bounding_boxes, lines_not_used):
    """Generates the netlist from computed line segments.

    Workflow:
        1. Insert all lines into a graph
        2. Connected components = net nodes (N001, N002, ...)
        3. Assign lines to clusters
        4. Identify components by their bounding box membership
        5. Generate netlist in format "Component N00x N00y"

    Class IDs: 2=current source, 4=resistor, 5=voltage source, 7=current arrow

    Args:
        lines_around_bounding_boxes: Line segments around bounding boxes.
        lines_not_used:              Lines without bounding box intersections.

    Returns:
        Tuple: (cluster_lines_list, netlist)
    """
    nodes_with_node_id = []
    nodes_grouped = []
    current_bounding_id = None
    i = 1
    all_lines = []
    G = nx.MultiGraph()

    # Collect all lines
    for lines_around_bb in lines_around_bounding_boxes:
        for line_segment in lines_around_bb:
            all_lines.append(line_segment)
    for line in lines_not_used:
        all_lines.append(line)

    # Build graph: points as nodes, lines as edges
    for line in all_lines:
        point1 = line[0][0][:2] if len(line[0]) > 2 else line[0]
        point2 = line[1][0][:2] if len(line[1]) > 2 else line[1]
        G.add_edge(*(point1, point2))

    # Connected components = net nodes
    clusters = list(nx.connected_components(G))
    cluster_line = assign_lines_to_clusters(clusters, all_lines)

    cluster_lines_list = []
    for key, value in cluster_line.items():
        cluster_lines_list.append(value)

    # Assign net node IDs
    for node in cluster_lines_list:
        for node_ in node:
            for point_ in node_:
                if len(point_) > 2:
                    nodes_with_node_id.append(point_ + (i,))
        i = i + 1

    # Sort and group by bounding ID
    nodes_sorted = sorted(nodes_with_node_id, key=lambda x: x[1])

    for node in nodes_sorted:
        if current_bounding_id != node[1]:
            nodes_grouped.append((node[1], node[2], node[3]))
        else:
            nodes_grouped[-1] += (node[3],)
        current_bounding_id = node[1]

    # Generate netlist strings
    r_cnt, i_cnt, u_cnt, idir_cnt = 1, 1, 1, 1
    netlist = []

    for group in nodes_grouped:
        class_id = group[1]
        if class_id == 4:
            component = f"R{r_cnt}"
            r_cnt += 1
        elif class_id == 5:
            component = f"U{u_cnt}"
            u_cnt += 1
        elif class_id == 2:
            component = f"I{i_cnt}"
            i_cnt += 1
        elif class_id == 7:
            component = f"Idir{idir_cnt}"
            idir_cnt += 1

        try:
            netlist.append(f"{component} N{str(group[2]).zfill(3)} N{str(group[3]).zfill(3)}")
        except IndexError:
            print("Index error: tuple size insufficient for netlist entry.")

    return cluster_lines_list, netlist


# ════════════════════════════════════════════════════════════════════════════════
# Visualization Functions
# ════════════════════════════════════════════════════════════════════════════════

# Color table for cluster visualization (BGR format)
CLUSTER_COLORS = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 128, 128),  # Gray
    (0, 128, 255),    # Orange
    (128, 0, 128),    # Purple
    (128, 128, 0),    # Olive
    (255, 192, 203),  # Pink
    (0, 128, 128),    # Teal
    (0, 64, 128),     # Navy
    (64, 128, 0),     # Dark olive green
    (255, 165, 0),    # Orange
    (128, 128, 255),  # Light blue
]


def visualize_cluster(image, cluster_centers):
    """Displays detected cluster centers (corners/crossings) as green dots."""
    image_cluster = np.copy(image)
    for center in cluster_centers:
        cv2.circle(image_cluster, (int(center[0]), int(center[1])), 8, (0, 255, 0), -1)
    show_image(image_cluster, "Cluster Centers")


def visualize_connections(image, lines, title="Connections"):
    """Draws connection lines in blue on the image."""
    image_with_lines = np.copy(image)
    for line in lines:
        cv2.line(image_with_lines, line[0], line[1], (255, 0, 0), 2)
    show_image(image_with_lines, title)


def visualize_two_pole_points(image, two_pole_points):
    """Draws two-pole connection points with detail information."""
    image_two_poles = image.copy()
    for point in two_pole_points:
        x, y = int(point[0]), int(point[1])
        class_id = int(point[2])
        tracking_id = int(point[3])
        position = int(point[4])
        cv2.circle(image_two_poles, (x, y), 5, (0, 0, 255), -1)
        text = f'Class: {class_id}, ID: {tracking_id}, Pos: {position}'
        cv2.putText(image_two_poles, text, (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (0, 0, 255), 1)
    # show_image(image_two_poles)
    return image_two_poles


def visualize_lines_around_boundingboxes(image, lines_around_boundingboxes):
    """Draws computed line segments around bounding boxes in green."""
    image_lines = image.copy()
    for line in lines_around_boundingboxes:
        for segment in line:
            start = segment[0][0][:2] if len(segment[0]) > 2 else segment[0]
            end = segment[1][0][:2] if len(segment[1]) > 2 else segment[1]
            cv2.line(image_lines, start, end, (0, 255, 0), 2)
    # show_image(image_lines)
    return image_lines


def visualize_connection_nodes(cluster_lines_list, image, endpoints, bounding_boxes_two_poles):
    """Draws the final result: components, colored connection lines, and node labels.

    Each net node (cluster) gets its own color. At the centroid of each cluster,
    the label (N001, N002, ...) is drawn with a white background.
    Components are labeled with their names (R1, U1, I1, ...).

    Args:
        cluster_lines_list:      Lines per cluster.
        image:                   Image to draw on.
        endpoints:               Detected endpoints.
        bounding_boxes_two_poles: Bounding boxes of two-poles.

    Returns:
        image: Annotated image.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    r_cnt, i_cnt, u_cnt, idir_cnt = 1, 1, 1, 1

    # Draw component labels
    for group in bounding_boxes_two_poles:
        x1, y1, x2, y2, class_id, _ = group
        if class_id == 4:
            label = f"R{r_cnt}"; r_cnt += 1
        elif class_id == 5:
            label = f"U{u_cnt}"; u_cnt += 1
        elif class_id == 2:
            label = f"I{i_cnt}"; i_cnt += 1
        elif class_id == 7:
            label = f"Idir{idir_cnt}"; idir_cnt += 1
        else:
            continue

        text_x = x2 + 10
        text_size, _ = cv2.getTextSize(label, font, 0.9, 1)
        text_y = -14 + y1 + (y2 - y1) // 2 + text_size[1] // 2
        cv2.putText(image, label, (text_x, text_y), font, 0.9, (0, 0, 0), 1)

    # Draw cluster lines in color and place node labels
    for cluster_index, cluster in enumerate(cluster_lines_list):
        color = CLUSTER_COLORS[cluster_index % len(CLUSTER_COLORS)]
        cluster_points = []

        for line in cluster:
            point1 = line[0][0][:2] if len(line[0]) > 2 else line[0]
            point2 = line[1][0][:2] if len(line[1]) > 2 else line[1]
            cluster_points.append(tuple(point1))
            cluster_points.append(tuple(point2))
            cv2.line(image, tuple(point1), tuple(point2), color, 2)

        # Draw node label at cluster centroid
        if cluster_points:
            unique_pts = list(set(cluster_points))
            cx = int(sum(p[0] for p in unique_pts) / len(unique_pts))
            cy = int(sum(p[1] for p in unique_pts) / len(unique_pts))
            node_label = f"N{(cluster_index + 1):03d}"

            text_size, _ = cv2.getTextSize(node_label, font, 0.5, 2)
            pad = 3
            # White background with colored border
            cv2.rectangle(image,
                          (cx - pad, cy - text_size[1] - pad),
                          (cx + text_size[0] + pad, cy + pad),
                          (255, 255, 255), cv2.FILLED)
            cv2.rectangle(image,
                          (cx - pad, cy - text_size[1] - pad),
                          (cx + text_size[0] + pad, cy + pad),
                          color, 1)
            cv2.putText(image, node_label, (cx, cy), font, 0.5, color, 2)

    # Endpoints as red circles
    for endpoint in endpoints:
        cv2.circle(image, (int(endpoint[0]), int(endpoint[1])), 8, (0, 0, 255), -1)

    show_image(image, "Result - Nodes & Components")
    return image


def visualize_finished_line_extraction(image, lines_not_used):
    """Shows the finished line extraction: blue lines + black endpoints."""
    image_lines = image.copy()
    for line in lines_not_used:
        cv2.line(image_lines, line[0], line[1], (255, 0, 0), 2)
        for point in line:
            cv2.circle(image_lines, point, 3, (0, 0, 0), -1)
    show_image(image_lines, "Finished Line Extraction")
    return image_lines


# ════════════════════════════════════════════════════════════════════════════════
# Image Display
# ════════════════════════════════════════════════════════════════════════════════

def show_image(image, title="Image"):
    """Displays or saves an image depending on VIS_OUTPUT_DIR setting."""
    if VIS_OUTPUT_DIR is not None:
        # Save to file instead of displaying
        safe_title = title.replace(" ", "_").replace("/", "-")
        filename = f"{VIS_CURRENT_STEM}_{safe_title}.png" if VIS_CURRENT_STEM else f"{safe_title}.png"
        out_path = Path(VIS_OUTPUT_DIR) / filename
        cv2.imwrite(str(out_path), image)
        print(f"  -> Saved: {out_path.name}")
    else:
        cv2.imshow(title, image)
        cv2.waitKey(1)
