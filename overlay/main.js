const {app, BrowserWindow, globalShortcut} = require('electron');

function create() {
  const win = new BrowserWindow({
    width: 1200, 
    height: 200, 
    frame: false, 
    transparent: true,
    alwaysOnTop: true, 
    resizable: true, 
    hasShadow: false,
    webPreferences: { 
      contextIsolation: true,
      nodeIntegration: false
    }
  });
  // 클릭 통과 설정 (마우스 이벤트 무시)
  win.setIgnoreMouseEvents(true, { forward: true });
  
  // HTML 파일 로드
  win.loadFile('overlay.html');
  
  // 개발 도구 (필요시 주석 해제)
  // win.webContents.openDevTools();
  
  // 단축키: 드래그 가능/불가 토글 (위치 조정 시)
  globalShortcut.register('CommandOrControl+Shift+O', () => {
    const ignore = win.isIgnoreMouseEvents();
    win.setIgnoreMouseEvents(!ignore, {forward: true});
    
    if (!ignore) {
      console.log('오버레이 창 드래그 가능 - 위치 조정 후 Cmd+Shift+O 다시 누르세요');
    } else {
      console.log('오버레이 창 클릭 통과 모드');
    }
  });
  
  // 창이 닫힐 때 전역 단축키 해제
  win.on('closed', () => {
    globalShortcut.unregisterAll();
  });
  
  // 창 위치를 화면 하단으로 설정
  win.on('ready-to-show', () => {
    const { screen } = require('electron');
    const primaryDisplay = screen.getPrimaryDisplay();
    const { width, height } = primaryDisplay.workAreaSize;
    
    // 화면 하단 중앙에 위치
    const x = Math.round((width - 1200) / 2);
    const y = height - 200; // 하단에서 200px 위
    
    win.setPosition(x, y);
    win.show();
  });
}

app.whenReady().then(() => {
  create();
  
  // macOS에서 앱이 활성화될 때 창 생성
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      create();
    }
  });
});

// 모든 창이 닫혔을 때 앱 종료 (macOS 제외)
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

// 앱 종료 시 전역 단축키 해제
app.on('will-quit', () => {
  globalShortcut.unregisterAll();
});