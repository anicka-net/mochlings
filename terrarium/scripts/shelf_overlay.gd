extends Node2D

# Renders the screen-fixed Caretaker Supplies Shelf (and dragged shelf item ghost)
# on a dedicated layer above MochlingView so creatures climbing near the top-right
# never draw over the supplies panel.


func _draw() -> void:
	var parent = get_parent()
	if parent != null and parent.has_method("_draw_shelf_overlay"):
		parent._draw_shelf_overlay(self)
