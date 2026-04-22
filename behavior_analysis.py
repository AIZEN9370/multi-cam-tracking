class BehaviorAnalyzer:
    def __init__(self, db_path="tracking_logs.db", loiter_limit=15.0):
        """
        Engine to detect suspicious behavior based on tracking history.
        loiter_limit: Seconds someone can be in one camera view before alerting.
        """
        self.db_path = db_path
        self.loiter_limit = loiter_limit  
        
        # Simulated topology logic (seconds it takes to physically move between them)
        # If someone moves faster than this, they teleported (impossible) or we matched wrongly,
        # or they are running (unusual speed).
        self.camera_graph = {
            "CamA": {"CamB": 5.0, "CamC": 8.0},
            "CamB": {"CamA": 5.0, "CamC": 4.0},
            "CamC": {"CamA": 8.0, "CamB": 4.0}
        }
        
        # {person_id: [(camera_id, timestamp), ...]}
        self.history = {}
        # Markov chain transition counts
        self.transitions = {}
        # To avoid spamming loitering alerts, remember last alert time
        self.last_loiter_alert = {}
        
    def check_behavior(self, person_id, current_cam, current_time):
        """
        Validates the last known position and current position to generate alerts.
        Returns a list of alert strings.
        """
        alerts = []
        if person_id == "Unknown" or not person_id.startswith("P"):
            return alerts
            
        if person_id not in self.history:
            self.history[person_id] = [(current_cam, current_time)]
            return alerts
            
        history_list = self.history[person_id]
        
        # 1. Check Loitering (staying in the same camera without transitioning)
        if current_cam == history_list[-1][0]:
            first_seen_this_period = current_time
            # trace back continuously in this camera
            for cam, t in reversed(history_list):
                if cam == current_cam:
                    first_seen_this_period = t
                else:
                    break
                    
            if (current_time - first_seen_this_period) > self.loiter_limit:
                # Debounce loitering alerts (1 every self.loiter_limit seconds)
                last_alert = self.last_loiter_alert.get(person_id, 0)
                if (current_time - last_alert) > self.loiter_limit:
                    alerts.append(f"LOITERING: {person_id} at {current_cam} for > {self.loiter_limit}s")
                    self.last_loiter_alert[person_id] = current_time
        else:
            # Transition occurred
            last_cam, last_time = history_list[-1]
            time_diff = current_time - last_time
            
            # 2. Check Unusual Speed / Teleportation
            if last_cam in self.camera_graph and current_cam in self.camera_graph[last_cam]:
                min_time = self.camera_graph[last_cam][current_cam]
                if time_diff < min_time:
                    alerts.append(f"SPEED ALERT: {person_id} moved {last_cam} -> {current_cam} in {time_diff:.1f}s (Min: {min_time}s)")
            
            # Update prediction transitions
            if last_cam not in self.transitions:
                self.transitions[last_cam] = {}
            self.transitions[last_cam][current_cam] = self.transitions[last_cam].get(current_cam, 0) + 1
            
            # 3. Check Looping Paths
            if len(history_list) >= 3:
                c1 = history_list[-3][0]
                c2 = history_list[-2][0]
                c3 = history_list[-1][0]
                if c1 == c3 and c2 == current_cam:
                    alerts.append(f"SUSPICIOUS PATH: {person_id} is looping between {c1} and {c2}")
                    
        self.history[person_id].append((current_cam, current_time))
        
        # Keep memory bounded
        if len(self.history[person_id]) > 30:
            self.history[person_id].pop(0)
            
        return alerts

    def predict_next(self, current_cam):
        """Simple Markov Chain prediction. Predicts the most likely next camera based on global history."""
        if current_cam in self.transitions and len(self.transitions[current_cam]) > 0:
            # Key with max value
            next_cam = max(self.transitions[current_cam], key=self.transitions[current_cam].get)
            total = sum(self.transitions[current_cam].values())
            confidence = (self.transitions[current_cam][next_cam] / total) * 100
            return f"{next_cam} ({confidence:.0f}%)"
        return "Unknown"
