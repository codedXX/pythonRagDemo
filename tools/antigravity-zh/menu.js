const zhMenuLabels = new Map(Object.entries(MENU_LABELS)); // 按原版可见标题查找中文，不改变菜单命令。
function localizeMenu(items) { // 递归翻译原生菜单树。
    for (const item of items) { // 遍历当前菜单层级。
        item.label = zhMenuLabels.get(item.label) ?? item.label; // 保留未收录的标题和动态项目名。
        if (item.submenu) localizeMenu(item.submenu.items); // 翻译已创建的子菜单。
    } // 完成此层级。
} // 保留原版菜单项及其点击处理函数。
localizeMenu(menu.items); // 在安装原生菜单前更新标题。
