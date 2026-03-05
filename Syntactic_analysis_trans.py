class DependencyParser:
    def __init__(self):
        self.SHIFT = "SHIFT"
        self.LEFT_ARC = "LEFT_ARC"
        self.RIGHT_ARC = "RIGHT_ARC"

        self.model = {"SHIFT": 1.0, "LEFT_ARC": 0.7, "RIGHT_ARC": 0.7}

    def parse(self, tokens):
        stack = [{'id': 0, 'word': 'ROOT', 'pos': 'ROOT', 'head': -1, 'deprel': 'root'}]
        buffer = [{'id': i + 1, 'word': tok[0], 'pos': tok[1], 'head': None, 'deprel': None}
                  for i, tok in enumerate(tokens)]
        arcs = []

        while buffer or len(stack) > 1:
            features = self.extract_features(stack, buffer)
            action = self.predict_action(features)

            if action == self.SHIFT and buffer:
                stack.append(buffer.pop(0))
            elif action == self.LEFT_ARC and len(stack) >= 2:
                # 创建左弧：栈顶词成为次顶词的依赖
                dependent = stack.pop()
                head = stack[-1]
                dependent['head'] = head['id']
                arcs.append(dependent)
            elif action == self.RIGHT_ARC and len(stack) >= 2:
                # 创建右弧：次顶词成为栈顶词的依赖
                head = stack.pop()
                dependent = stack[-1]
                dependent['head'] = head['id']
                arcs.append(dependent)
                stack.append(head)  # 头部词放回栈中
            else:
                # 后备策略：若不允许操作则移进
                if buffer: stack.append(buffer.pop(0))

        return sorted(arcs + stack, key=lambda x: x['id'])

    def extract_features(self, stack, buffer):
        """提取当前状态的特征（实际项目中应有更丰富的特征集）"""
        features = {}
        # 堆栈顶部两个元素
        features['s0_word'] = stack[-1]['word'] if stack else '###'
        features['s0_pos'] = stack[-1]['pos'] if stack else '###'

        # 缓冲区首个元素
        features['b0_word'] = buffer[0]['word'] if buffer else '###'
        features['b0_pos'] = buffer[0]['pos'] if buffer else '###'

        # 堆栈次顶元素
        features['s1_pos'] = stack[-2]['pos'] if len(stack) >= 2 else '###'
        return features

    def predict_action(self, features):
        if len(features) == 0:
            return self.SHIFT

        if features['s0_pos'].startswith('VB') and features['b0_pos'].startswith('NN'):
            return self.LEFT_ARC

        if features['s0_pos'] == 'IN' and features['b0_pos'].startswith('NN'):
            return self.RIGHT_ARC

        return self.SHIFT


if __name__ == "__main__":
    sentence = [('The', 'DT'), ('cat', 'NN'), ('chases', 'VBZ'), ('the', 'DT'), ('mouse', 'NN')]

    # 执行解析
    parser = DependencyParser()
    result = parser.parse(sentence)

    # 打印结果
    print("ID\tWORD\tHEAD\tDEPREL")
    print("======================================")
    for token in result:
        print(f"{token['id']}\t{token['word']}\t{token['head']}\t{token.get('deprel', 'root')}")