# scripts/predict_classifier.py
import joblib
import numpy as np

MODEL_PATH = "results/models/rf_classifier.joblib"
SCALER_PATH = "results/models/feature_scaler.joblib"
FEATS_PATH  = "results/models/feature_list.txt"

class RiskClassifier:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with open(FEATS_PATH, "r") as f:
            self.feat_names = [ln.strip() for ln in f.readlines()]
        self.prev = None

    def _derive_features(self, cur):
        # cur: dict with keys matching raw inputs used in dataset build
        # expects: head_yaw (deg or rad ok), head_pitch, eye_x_t, eye_y_t, eye_z_t
        # plus we need prev to compute velocities; if prev is None, set zeros.
        def to_rad(x):
            x = float(x)
            return np.deg2rad(x) if abs(x) > np.pi else x

        yaw = to_rad(cur["head_yaw"]); pitch = to_rad(cur["head_pitch"])
        ex, ey, ez = cur["eye_x_t"], cur["eye_y_t"], cur["eye_z_t"]

        if self.prev is None:
            yaw_vel = 0.0; pitch_vel = 0.0
            gaze_vel = 0.0
        else:
            yaw_vel = (yaw - self.prev["yaw"]) * 120.0
            pitch_vel = (pitch - self.prev["pitch"]) * 120.0
            gaze_vel = np.linalg.norm(np.array([ex,ey,ez]) - np.array([self.prev["ex"],self.prev["ey"],self.prev["ez"]])) * 120.0

        hx = np.cos(pitch) * np.cos(yaw); hy = np.cos(pitch) * np.sin(yaw); hz = np.sin(pitch)
        dots = np.clip(hx*ex + hy*ey + hz*ez, -1.0, 1.0)
        eye_head_offset_deg = np.rad2deg(np.arccos(dots))

        feats = {
            "head_yaw": np.rad2deg(yaw),
            "head_pitch": np.rad2deg(pitch),
            "eye_x_t": ex, "eye_y_t": ey, "eye_z_t": ez,
            "yaw_vel_deg_s": np.rad2deg(yaw_vel),
            "pitch_vel_deg_s": np.rad2deg(pitch_vel),
            "gaze_vel_xyz": gaze_vel,
            "eye_head_offset_deg": eye_head_offset_deg
        }

        self.prev = {"yaw": yaw, "pitch": pitch, "ex": ex, "ey": ey, "ez": ez}
        # vectorize to 2D for scaler
        X = np.array([[feats.get(name, 0.0) for name in self.feat_names]], dtype=float)
        Xs = self.scaler.transform(X)
        prob = self.model.predict_proba(Xs)[0,1]
        pred = int(prob >= 0.5)
        return pred, float(prob)

if __name__ == "__main__":
    clf = RiskClassifier()
    # example usage
    cur = {"head_yaw": 10.0, "head_pitch": 0.0, "eye_x_t": 0.2, "eye_y_t": 0.1, "eye_z_t": 0.97}
    print(clf._derive_features(cur))
