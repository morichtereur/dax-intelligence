from app.ranking import fuse, named_companies

COMPANIES = ["BMW", "Mercedes", "MunichRe", "SAP", "Siemens", "SiemensEnergy", "VW"]


def test_the_first_hit_of_each_search_is_never_dropped():
    both = [f"b{i}" for i in range(31)]
    best = fuse(both + ["x"], ["only_keyword"] + both, 8)
    assert len(best) == 8
    assert "only_keyword" in best and "b0" in best


def test_order_is_unchanged_when_both_first_hits_are_already_in():
    assert fuse(["a", "b", "c"], ["b", "a", "d"], 3) == ["a", "b", "c"]


def test_companies_are_found_under_the_names_people_use():
    assert named_companies("Compare how BMW and Mercedes-Benz frame EV costs", COMPANIES) == ["BMW", "Mercedes"]
    assert named_companies("How do Munich Re and Volkswagen differ?", COMPANIES) == ["MunichRe", "VW"]


def test_siemens_energy_is_not_siemens():
    assert named_companies("How did Siemens Energy do?", COMPANIES) == ["SiemensEnergy"]
    assert named_companies("Siemens and Siemens Energy", COMPANIES) == ["Siemens", "SiemensEnergy"]
