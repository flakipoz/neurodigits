class Pile:
    def __init__(self):
        self.elements = []

    def empiler(self, x):
        self.elements.append(x)

    def depiler(self):
        return self.elements.pop()

    def est_vide(self):
        return len(self.elements) == 0

    def sommet(self):
        if self.est_vide():
            return None
        return self.elements[-1]


if __name__ == "__main__":
    p = Pile()
    p.empiler("trait 1")
    p.empiler("trait 2")
    print(p.depiler())
    print(p.sommet())