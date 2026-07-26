from dzai.census_br import CensusBR
from dzai import AnswerMatch1

x = CensusBR().resolve_maps_to()
g = AnswerMatch1.GroundTruth.of_graph(x.maps_to)
g.to_pydot().write_svg('census-maps-to.svg')
