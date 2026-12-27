import os
from datetime import datetime

class Logger:
    def __init__(self, task_index):
        self.logs_path = os.path.join('logs', str(task_index))
        self._ensure_directory_exists(self.logs_path)
        log_filename = datetime.now().strftime('%m%d%H%M%S') + '.log'
        self.log_file_path = os.path.join(self.logs_path, log_filename)
        self.log_file = open(self.log_file_path, 'w')

    def _ensure_directory_exists(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def write(self, *args):
        message = ' '.join(map(str, args))
        self.log_file.write(message + '\n')
        self.log_file.flush()

    def write_and_print(self, *args):
        message = ' '.join(map(str, args))
        print(message)
        self.log_file.write(message + '\n')
        self.log_file.flush()

    def write_to_top(self, *args):
        message = ' '.join(map(str, args)) + '\n'
        with open(self.log_file_path, 'r+') as file:
            current_content = file.read()
            file.seek(0, 0)
            file.write(message + current_content)
            file.flush()

    def close(self):
        if self.log_file:
            self.log_file.close()

    def add_suffix(self, suffix):
        suffix = str(suffix)
        base, ext = os.path.splitext(self.log_file_path)
        new_filename = base + '_' + suffix + ext
        os.rename(self.log_file_path, new_filename)
        self.log_file_path = new_filename