class SharedMemory:
    def __init__(self):
        self.terrain = {}
        self.contacts = set()
        self.verified = set()

    def publish(self, positions, terrain, contacts):
        self.positions = tuple(positions)
        self.terrain.update(terrain)
        self.contacts.update(contacts)
