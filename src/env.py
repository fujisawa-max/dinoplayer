import time
import numpy as np
from PIL import Image
from io import BytesIO
from selenium import webdriver
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.common.exceptions import WebDriverException


class ChromeDinoEnv:
    def __init__(self, chromedriver_path=None, headless=False):
        options = Options()
        if headless:
            options.add_argument('--headless=new')
        options.add_argument('--disable-gpu')
        options.add_argument('--no-sandbox')
        if chromedriver_path:
            service = Service(executable_path=chromedriver_path)
            self.driver = webdriver.Chrome(service=service, options=options)
        else:
            self.driver = webdriver.Chrome(options=options)
        # 小さめウィンドウにしてスクリーンショットを取りやすくする
        self.driver.set_window_size(600, 150)
        # chrome://dino を開く際、ネットワーク切断エラー等で WebDriverException が出る
        # 場合があるので捕まえて続行する
        try:
            self.driver.get('chrome://dino')
        except WebDriverException:
            pass
        time.sleep(1.0)
        self.body = self.driver.find_element(By.TAG_NAME, 'body')

    def reset(self):
        # スペースで開始
        self.body.send_keys(Keys.SPACE)
        time.sleep(0.12)
        return self._screenshot()

    def step(self, action):
        # action: 0=do nothing, 1=jump
        if action == 1:
            self.body.send_keys(Keys.ARROW_UP)
        # ゲーム内での経過時間を少し待つ
        time.sleep(0.06)
        obs = self._screenshot()
        done = self._is_game_over()
        reward = 0.1 if not done else -1.0
        return obs, reward, done, {}

    def _screenshot(self):
        png = self.driver.get_screenshot_as_png()
        img = Image.open(BytesIO(png)).convert('L')
        img = img.resize((84, 84))
        arr = np.array(img, dtype=np.uint8)
        return arr

    def _is_game_over(self):
        try:
            return bool(self.driver.execute_script('return Runner.instance_.crashed'))
        except Exception:
            return False

    def close(self):
        try:
            self.driver.quit()
        except Exception:
            pass
