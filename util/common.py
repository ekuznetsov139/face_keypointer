base_character_view_col_id = 8
base_character_view_col_frame_num = 9
np_char_infos = None

class base_character_view:
    row: int
    view: str
    def __init__(self):
        pass
    def get_id(self):
        return int(np_char_infos[self.row, base_character_view_col_id])
    def set_id(self, x):
        np_char_infos[self.row, base_character_view_col_id] = x
    def get_frame_num(self):
        return int(np_char_infos[self.row, base_character_view_col_frame_num])
    def set_frame_num(self, i):
        np_char_infos[self.row, base_character_view_col_frame_num] = i
    # comparison
    def __eq__(self, other):
        return self.row == other.row and self.view == other.view
    def __lt__(self, other):
        if self.row < other.row:
            return True
        if self.row > other.row:
            return False
        return self.view < other.view
