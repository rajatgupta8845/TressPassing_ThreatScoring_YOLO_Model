import os
import argparse
import cv2
from ultralytics import YOLO





GENERAL_MODEL_PATH = "yolov8n.pt"

                                       # Optional custom model for gun/stick/knife detection
CUSTOM_WEAPON_MODEL_PATH = "models/custom_weapon_model.pt"

FRAME_WIDTH = 960

PERSON_CONF = 0.35
CAR_CONF = 0.35
WEAPON_CONF = 0.25
UMBRELLA_CONF = 0.30

WEAPON_NEAR_PERSON_DISTANCE = 120


def normalize_label(label):
    """
    Converts model labels into our project labels.

    Final weapon labels allowed:
    - knife
    - gun
    - stick

    Umbrella is separate, not a weapon.
    """

    label = label.lower().strip()
    label = label.replace(" ", "_")
    label = label.replace("-", "_")

    # Knife
    if label in ["knife"]:
        return "knife"

    # Gun / pistol
    if label in ["gun", "pistol", "handgun", "rifle"]:
        return "gun"

    # Stick-like objects
    if label in [
        "stick",
        "rod",
        "stick_or_rod",
        "baseball_bat",
        "bat",
        "wooden_stick",
        "metal_rod"
    ]:
        return "stick"

    # Umbrella
    if label in ["umbrella"]:
        return "umbrella"

    return label


def is_weapon(label):
    return label in ["knife", "gun", "stick"]


def weapon_score(label):
    if label == "gun":
        return 95

    if label == "knife":
        return 85

    if label == "stick":
        return 75

    return 0




def resize_frame(frame, width=960):
    h, w = frame.shape[:2]

    if w == width:
        return frame

    scale = width / w
    new_h = int(h * scale)

    return cv2.resize(frame, (width, new_h))


def get_right_half_zone(frame):
    h, w = frame.shape[:2]

    x1 = w // 2
    y1 = 0
    x2 = w
    y2 = h

    return (x1, y1, x2, y2)


def box_center(box):
    x1, y1, x2, y2 = box

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    return cx, cy


def center_inside_box(center, box):
    cx, cy = center
    x1, y1, x2, y2 = box

    return x1 <= cx <= x2 and y1 <= cy <= y2


def box_distance(box1, box2):
    """
    Calculates distance between two boxes.
    If boxes overlap, distance is 0.
    """

    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    dx = max(a1 - x2, x1 - a2, 0)
    dy = max(b1 - y2, y1 - b2, 0)

    return (dx * dx + dy * dy) ** 0.5


def draw_box(frame, box, label, color):
    x1, y1, x2, y2 = [int(v) for v in box]

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        frame,
        label,
        (x1, max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


def get_threat_level(score):
    if score >= 85:
        return "CRITICAL"
    elif score >= 70:
        return "HIGH"
    elif score >= 50:
        return "MEDIUM"
    elif score > 0:
        return "LOW"
    else:
        return "NORMAL"



class SimpleThreatDetector:
    def __init__(self):
        print("[INFO] Loading general YOLO model...")
        self.general_model = YOLO(GENERAL_MODEL_PATH)

        self.weapon_model = None

        if os.path.exists(CUSTOM_WEAPON_MODEL_PATH):
            print("[INFO] Loading custom weapon model...")
            self.weapon_model = YOLO(CUSTOM_WEAPON_MODEL_PATH)
        else:
            print("[INFO] No custom weapon model found.")
            print("[INFO] YOLOv8 can detect person, car, umbrella, and sometimes knife.")
            print("[INFO] Gun and stick detection usually need a custom trained model.")

    def detect_from_model(self, frame, model):
        persons = []
        cars = []
        weapons = []
        umbrellas = []

        results = model.predict(frame, verbose=False)[0]
        names = results.names

        for box_data in results.boxes:
            class_id = int(box_data.cls[0])
            original_label = names[class_id]
            label = normalize_label(original_label)
            conf = float(box_data.conf[0])
            box = tuple(box_data.xyxy[0].tolist())

            # Person
            if label == "person" and conf >= PERSON_CONF:
                persons.append({
                    "box": box,
                    "label": "person",
                    "conf": conf
                })

            # Car only
            elif label == "car" and conf >= CAR_CONF:
                cars.append({
                    "box": box,
                    "label": "car",
                    "conf": conf
                })

            # Only knife, gun, stick are weapons
            elif is_weapon(label) and conf >= WEAPON_CONF:
                weapons.append({
                    "box": box,
                    "label": label,
                    "conf": conf
                })

            # Umbrella is separate
            elif label == "umbrella" and conf >= UMBRELLA_CONF:
                umbrellas.append({
                    "box": box,
                    "label": "umbrella",
                    "conf": conf
                })

        return persons, cars, weapons, umbrellas

    def process_frame(self, frame):
        right_zone = get_right_half_zone(frame)

        persons, cars, weapons, umbrellas = self.detect_from_model(
            frame,
            self.general_model
        )

        # If custom weapon model exists, add its weapon detections
        if self.weapon_model is not None:
            _, _, custom_weapons, custom_umbrellas = self.detect_from_model(
                frame,
                self.weapon_model
            )

            weapons.extend(custom_weapons)
            umbrellas.extend(custom_umbrellas)

        final_persons = []
        final_cars = []
        final_weapons = []
        final_umbrellas = []

        score = 0
        reasons = []

        # Keep only persons in right half
        for person in persons:
            center = box_center(person["box"])

            if center_inside_box(center, right_zone):
                person["weapons"] = []
                person["has_umbrella"] = False

                final_persons.append(person)

                score = max(score, 40)
                reasons.append("person in right half")

        # Keep only cars in right half
        for car in cars:
            center = box_center(car["box"])

            if center_inside_box(center, right_zone):
                final_cars.append(car)

                score = max(score, 50)
                reasons.append("car in right half")

        # Keep only weapons in right half
        for weapon in weapons:
            center = box_center(weapon["box"])

            if center_inside_box(center, right_zone):
                final_weapons.append(weapon)

                # Weapon visible but not yet linked to person
                score = max(score, 60)
                reasons.append(f"{weapon['label']} detected in right half")

        # Keep only umbrellas in right half
        for umbrella in umbrellas:
            center = box_center(umbrella["box"])

            if center_inside_box(center, right_zone):
                final_umbrellas.append(umbrella)

                score = max(score, 35)
                reasons.append("umbrella detected in right half")

        # Match weapons and umbrella to nearby person
        for person in final_persons:

            # Weapon near person
            for weapon in final_weapons:
                distance = box_distance(person["box"], weapon["box"])

                if distance <= WEAPON_NEAR_PERSON_DISTANCE:
                    weapon_name = weapon["label"]

                    if weapon_name not in person["weapons"]:
                        person["weapons"].append(weapon_name)

                    score = max(score, weapon_score(weapon_name))
                    reasons.append(f"person with {weapon_name}")

            # Umbrella near person
            for umbrella in final_umbrellas:
                distance = box_distance(person["box"], umbrella["box"])

                if distance <= WEAPON_NEAR_PERSON_DISTANCE:
                    person["has_umbrella"] = True

                    score = max(score, 45)
                    reasons.append("person with umbrella")

        level = get_threat_level(score)

        return {
            "persons": final_persons,
            "cars": final_cars,
            "weapons": final_weapons,
            "umbrellas": final_umbrellas,
            "score": score,
            "level": level,
            "reasons": list(set(reasons)),
            "right_zone": right_zone
        }



def draw_results(frame, result):
    right_zone = result["right_zone"]
    x1, y1, x2, y2 = right_zone

    # Draw right-half zone
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    cv2.putText(
        frame,
        "RIGHT HALF DETECTION ZONE",
        (x1 + 10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Draw cars
    for car in result["cars"]:
        label = f"CAR {car['conf']:.2f}"
        draw_box(frame, car["box"], label, (255, 0, 0))

    # Draw umbrellas
    for umbrella in result["umbrellas"]:
        label = f"UMBRELLA {umbrella['conf']:.2f}"
        draw_box(frame, umbrella["box"], label, (255, 255, 0))

    # Draw weapons
    for weapon in result["weapons"]:
        label = f"WEAPON: {weapon['label']} {weapon['conf']:.2f}"
        draw_box(frame, weapon["box"], label, (0, 0, 255))

    # Draw persons
    for person in result["persons"]:
        if person["weapons"]:
            label = "PERSON + " + ",".join(person["weapons"])
            color = (0, 0, 255)

        elif person["has_umbrella"]:
            label = f"PERSON + UMBRELLA {person['conf']:.2f}"
            color = (255, 255, 0)

        else:
            label = f"PERSON {person['conf']:.2f}"
            color = (0, 255, 0)

        draw_box(frame, person["box"], label, color)

    # Threat banner
    score = result["score"]
    level = result["level"]
    reasons = ", ".join(result["reasons"]) if result["reasons"] else "none"

    banner = f"THREAT: {level} | SCORE: {score}/100 | {reasons}"

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)

    if level in ["CRITICAL", "HIGH"]:
        banner_color = (0, 0, 255)
    elif level == "MEDIUM":
        banner_color = (0, 255, 255)
    elif level == "LOW":
        banner_color = (0, 255, 0)
    else:
        banner_color = (255, 255, 255)

    cv2.putText(
        frame,
        banner,
        (10, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        banner_color,
        2
    )

    return frame


#  main block
def open_source(source):
    try:
        source = int(source)
    except ValueError:
        pass

    return cv2.VideoCapture(source)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="0",
        help="Use 0 for webcam or give video path"
    )

    args = parser.parse_args()

    detector = SimpleThreatDetector()

    cap = open_source(args.source)

    if not cap.isOpened():
        print("[ERROR] Could not open source:", args.source)
        return

    print("[INFO] Running detection. Press Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("[INFO] Video ended or camera not readable.")
            break

        frame = resize_frame(frame, FRAME_WIDTH)

        result = detector.process_frame(frame)

        frame = draw_results(frame, result)

        cv2.imshow("Right Half Threat Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()