from balance import Team, simulate, HEIGHT, GAP

def test_hover_walk_recover_stop():
    frames = simulate()
    assert len(frames)==360
    assert all(abs(f['dog'][2])<.05 and abs(f['dog'][1]-.44)<.03 for f in frames)
    assert all(abs(f['drone'][1]-HEIGHT)<.05 for f in frames)
    assert abs(frames[59]['dog'][0])<.01
    assert any(f['waiting'] for f in frames[150:210])
    assert not any(f['waiting'] for f in frames[210:])
    assert frames[-1]['dog'][0]>1.5
    assert abs(frames[-1]['dog'][0]-frames[-30]['dog'][0])<.01
    assert abs(frames[-1]['dog'][0]-frames[-1]['drone'][0]-GAP)<.02

def test_dog_tilt_pauses_both():
    team = Team()
    team.dog.angle = .18
    team.step(True)
    assert team.wait and team.speed==0
