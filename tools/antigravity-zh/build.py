"""为 macOS Antigravity 2.38.0 创建独立简体中文副本。"""  # 说明构建目标。
import hashlib  # 计算 Electron 资源完整性摘要。
import io  # 在内存中读取应用自带的界面资源包。
import json  # 解析 ASAR 索引和 JavaScript 字符串。
import mmap  # 定位资源包时避免复制整个可执行文件。
import plistlib  # 读写副本的应用信息。
import re  # 匹配界面属性和可见子节点。
import struct  # 读取 ZIP 和 ASAR 的长度字段。
import subprocess  # 调用 macOS 自带的复制和签名工具。
import sys  # 获取目标路径。
import tempfile  # 暂存构建结果，验证后再交付。
import zipfile  # 输出服务器原生支持的 ZIP 界面包。
from pathlib import Path  # 处理应用和资源路径。

DEFAULT_SOURCE = Path('/Applications/Antigravity.app')  # 首次构建时使用标准安装路径。
WORDS = dict(line.split('\t') for line in Path(__file__).with_name('strings.tsv').read_text().splitlines())  # 加载中英文对照表。
def js(value):  # 生成合法的 JavaScript 字符串常量。
    return json.dumps(value, ensure_ascii=False)  # 保留中文字符以节省体积。

def once(source, old, new):  # 对当前版本的固定位置进行替换。
    if source.count(old) != 1:  # 出现多个位置或版本变化时停止构建。
        raise ValueError(f'未匹配唯一的界面位置 {old!r}')  # 提示具体的版本差异。
    return source.replace(old, new, 1)  # 只改动核实的目标。

def translate(source):  # 翻译静态显示文案，保留路由、状态和用户输入。
    props = r'(?<![\w$])(?:label|title|sidebarLabel|tooltipText|tooltip|description|placeholder|confirmLabel|submitLabel|text|primaryCtaText|secondaryCtaText|"aria-label"):\s*'  # 界定可见属性。
    child = r'(?:\}|null),\s*'  # 支持字面属性对象或空属性之后的 React 文本。
    pattern = rf'(?P<prefix>{props}|{child})(?P<literal>"[^"\\\n]*")'  # 排除转义内容及动态表达式。
    edits = 0  # 统计实际替换的显示位置。
    def localize(match):  # 检查该字符串是否为已知界面文案。
        nonlocal edits  # 更新本次构建的显示位置计数。
        word = match['literal'][1:-1]  # 读取不带引号的英文文案。
        if word not in WORDS:  # 保留未收录的文案。
            return match[0]  # 输出原始源代码。
        if match['prefix'].lstrip().startswith(('}', 'null')) and not re.match(r'\s*\)', source[match.end():match.end()+12]):  # 仅选择末尾的文本子节点。
            return match[0]  # 避免改动后续逻辑参数。
        edits += 1  # 记下已替换的属性或子节点。
        return match['prefix'] + js(WORDS[word])  # 只替换显示值。
    source = re.sub(pattern, localize, source)  # 写入静态中文文案。
    for line in Path(__file__).with_name('display.tsv').read_text().splitlines():  # 翻译已逐项核对的固定界面句子。
        english, chinese = line.split('\t')  # 读取英文原文和简体译文。
        source = source.replace(json.dumps(english, ensure_ascii=True), js(chinese))  # 匹配构建产物中的 Unicode 转义。
    for english, chinese in [('Hey ${a}, what should we build today?', '你好，${a}，今天想做什么？'),('Welcome back, ${a}. Where should we pick up?', '欢迎回来，${a}。想从哪里继续？'),("Good to see you, ${a}. What's next?", '很高兴见到你，${a}。接下来做什么？'),('Help us improve ${a}.','帮助我们改进 ${a}。')]:  # 翻译保留变量的模板。
        source = once(source, '`'+english+'`', '`'+chinese+'`')  # 只更改显示模板，保留用户名称和产品名。
    source = once(source,'T?"Add Workspace":"Create New Project"', 'T?"添加工作区":"创建新项目"')  # 翻译侧栏创建项目按钮。
    source = once(source, 'label:d.project4k.title,description:d.project4k.description', 'label:"知识工作",description:"适合研究、写作和日常任务的简洁界面。"')  # 翻译布局选择器的知识工作选项。
    source = once(source, 'label:d.default.title,description:d.default.description', 'label:"软件工程",description:"用于编程、开发工具和管理智能体的完整界面。"')  # 翻译布局选择器的软件工程选项。
    screens = {key: WORDS[key] for key in 'General Account Appearance Shortcuts Notifications Models Customizations Browser Developer Running Workspaces'.split()}  # 设置导航中复用英文内部键的栏目。
    source = once(source, '?"Workspaces":cjc.get(a)??a', '?"工作区":(' + js(screens) + ')[a]??cjc.get(a)??a')  # 仅翻译栏目显示函数的返回值。
    source = once(source, 'X==="consumer"?"Continue with Google":X==="gcp"?"Continue with Google Cloud"', 'X==="consumer"?"使用 Google 继续":X==="gcp"?"使用 Google Cloud 继续"')  # 翻译登录按钮的可见选项。
    print(f'已替换 {edits} 处静态文案，并处理设置导航和登录按钮。')  # 汇报实际覆盖情况。
    return source  # 返回汉化后的界面代码。

def web_bundle(resources):  # 使用原版服务器支持的外部界面资源包。
    with (resources/'bin/language_server').open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as binary:  # 只读映射原版服务程序。
        end = binary.rfind(b'PK\x05\x06')  # 定位此版本嵌入的界面 ZIP 尾记录。
        size, offset, comment = struct.unpack_from('<IIH', binary, end+12)  # 读取中央目录及注释尺寸。
        embedded = io.BytesIO(binary[end-size-offset:end+22+comment])  # 截取完整界面包。
    with zipfile.ZipFile(embedded) as old, zipfile.ZipFile(resources/'zh-ui.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as new:  # 生成本机服务可直接加载的 ZIP。
        for name in old.namelist():  # 保留原版所有相对资源路径。
            data = old.read(name)  # 获取当前资源。
            if name == 'main.js':  # 只翻译前端入口。
                data = translate(data.decode()).encode()  # 写回 UTF-8 显示文案。
            new.writestr(name, data)  # 将资源压缩写入新包。

def update_asar(archive):  # 在副本中配置界面包和菜单文案。
    blob = archive.read_bytes()  # 读取原有的 Electron 资源归档。
    _, header_size, _, json_size = struct.unpack_from('<4I', blob)  # 解析 Chromium Pickle 索引长度。
    tree = json.loads(blob[16:16+json_size])  # 获取资源树。
    payload = bytearray(blob[8+header_size:])  # 保留其他模块的偏移和数据。
    updates = {  # 每个条目指定一个版本已核对的修改点。
        'languageServer': [("'--enable_sidecars',", "'--enable_sidecars',\n            '--web_bundle_path=' + path_1.default.join(process.resourcesPath, 'zh-ui.zip'),")],  # 使用服务器原生的外部界面资源选项。
        'menu': [("label: 'New Window',", "label: '新建窗口',"), ("label: 'Docs',", "label: '文档',"), ("label: 'Zoom In',", "label: '放大',")],  # 翻译应用定义的菜单项。
        'updater': [(js(a)+';', js(b)+';') for a,b in [('Check for Updates','检查更新'),('Checking for Updates...','正在检查更新…'),('Downloading Update...','正在下载更新…'),('Restart to Update','重新启动以更新')]],  # 保持菜单状态与点击处理使用同一文案。
    }  # 完成原生模块修改清单。
    labels = dict(line.split('\t') for line in Path(__file__).with_name('menu.tsv').read_text().splitlines())  # 加载 macOS 菜单词表。
    menu_script = Path(__file__).with_name('menu.js').read_text().replace('MENU_LABELS',js(labels))  # 在构建时嵌入中文菜单名。
    marker = '// Re-apply the menu so the change takes effect.'  # 定位原版装配完成的菜单。
    updates['menu'].append((marker,menu_script+marker))  # 保留菜单快捷键和回调。
    for name, pairs in updates.items():  # 逐个更新需要汉化的原生模块。
        item = tree['files']['dist']['files'][name+'.js']  # 定位模块索引。
        start = int(item['offset'])  # 读取原始起点。
        text = payload[start:start+item['size']].decode()  # 取得该模块的源文本。
        for old, new in pairs:  # 应用已核对的修改。
            text = once(text, old, new)  # 严格限制每处修改的位置。
        data = text.encode()  # 编码修改后的模块。
        digest = hashlib.sha256(data).hexdigest()  # 计算模块的完整性摘要。
        item.update(offset=str(len(payload)), size=len(data))  # 将索引指向归档尾部的新版本。
        assert len(data) <= item['integrity']['blockSize']  # 这三个模块在此版本中各占一个校验块。
        item['integrity'].update(hash=digest, blocks=[digest])  # 更新文件和块级校验值。
        payload.extend(data)  # 追加新模块。
    header = json.dumps(tree, separators=(',', ':'), ensure_ascii=False).encode()  # 序列化紧凑的资源树。
    padded = (len(header)+3) & ~3  # 按四字节对齐 Chromium 字符串。
    if len(header) != json_size:  # 当前版本可原位更新头部；尺寸变化时阻止覆盖载荷。
        raise ValueError('索引尺寸与 2.38.0 原版不一致。')  # 提示需要重新核对版本。
    with archive.open('r+b') as file:  # 只修改克隆中有变化的数据块。
        file.seek(16)  # 跳过保持不变的索引长度字段。
        file.write(header.ljust(padded,b'\0'))  # 就地写入新索引。
        file.seek(0,2)  # 定位到原始归档末尾。
        file.write(payload[len(blob)-8-header_size:])  # 只写追加的三个模块以节约磁盘空间。
    return hashlib.sha256(header).hexdigest()  # 供 Info.plist 记录头部摘要。

def build(target, source):  # 用同卷克隆创建可单独打开的应用。
    if target.exists() or target.suffix != '.app':  # 只接受尚未使用的应用路径。
        raise SystemExit('请选择一个尚不存在的 .app 目标路径。')  # 避免覆盖用户文件。
    subprocess.run(['codesign','--verify','--deep','--strict',source], check=True)  # 只使用签名完整的原版资源。
    info = plistlib.loads((source/'Contents/Info.plist').read_bytes())  # 获取安装版本。
    if info['CFBundleShortVersionString'] != '2.38.0':  # 确认资源结构与翻译锚点的版本。
        raise SystemExit('当前补丁仅适配 Antigravity 2.38.0。')  # 防止在其他版本误用。
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:  # 同卷暂存，出错自动清理。
        app = Path(staging)/target.name  # 确定克隆的临时位置。
        subprocess.run(['cp','-cR',source,app], check=True)  # 通过 APFS 写时复制共享未变更的文件。
        resources = app/'Contents/Resources'  # 定位副本资源。
        web_bundle(resources)  # 创建汉化界面包。
        info['ElectronAsarIntegrity']['Resources/app.asar']['hash'] = update_asar(resources/'app.asar')  # 同步 Electron 的归档校验信息。
        (app/'Contents/Info.plist').write_bytes(plistlib.dumps(info))  # 仅更新副本的资源信息。
        entitlements = plistlib.loads(subprocess.check_output(['codesign','-d','--entitlements','-','--xml',source]))  # 读取原版的已签名权限。
        entitlements['com.apple.security.cs.disable-library-validation'] = True  # 为本地签名宿主启用下一行清单限定的第三方框架。
        allowed = {'team-identifier':'EQHXZ8M8AV','signing-identifier':{'$in':['com.github.Electron.framework','com.electron.mantle','com.electron.reactive','com.github.Squirrel','libffmpeg','libvk_swiftshader']}}  # 限定 Google 签署的六个原版框架及动态库。
        policy = Path(staging)/'libraries.plist'  # 只在签名过程中保存加载清单。
        rights = Path(staging)/'rights.plist'  # 临时保存应用权限。
        policy.write_bytes(plistlib.dumps(allowed))  # 将精确允许的框架写为 macOS 约束。
        rights.write_bytes(plistlib.dumps(entitlements))  # 写入从原版继承的权限及本地加载设置。
        subprocess.run(['codesign','--validate-constraint',policy], check=True)  # 先验证加载约束格式。
        subprocess.run(['codesign','--force','--sign','-','--preserve-metadata=identifier,flags','--library-constraint',policy,'--entitlements',rights,app], check=True)  # 仅签署副本主应用，框架继续使用 Google 签名。
        subprocess.run(['codesign','--verify','--strict','--deep',app], check=True)  # 验证副本及其嵌套签名。
        app.rename(target)  # 验证成功后交付副本。

if __name__ == '__main__':  # 允许直接运行构建器。
    original = Path(sys.argv[2]) if len(sys.argv) == 3 else DEFAULT_SOURCE  # 已安装汉化版时，可在第二个参数指定原版备份。
    build(Path(sys.argv[1]).absolute(), original)  # 从原版生成位于指定路径的新副本。
